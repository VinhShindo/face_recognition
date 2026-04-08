import threading
import queue
import cv2
import os
import numpy as np
import time
from datetime import datetime, timedelta
from flask import Flask, render_template, Response, request, jsonify
from flask import session, redirect, url_for
import insightface
from insightface.app.common import Face
import psycopg2
import atexit
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
from concurrent.futures import ThreadPoolExecutor, as_completed

class VideoCapture:
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.q = queue.Queue()
        t = threading.Thread(target=self._reader)
        t.daemon = True
        t.start()

    def _reader(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            if not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def release(self):
        self.cap.release()

app = Flask(__name__)

SESSION_CODE = ""
FACE_INFO_LIST = []

anti_spoof = None
image_cropper = None
detector = None
model = None
model_loaded = False 

url = "rtsp://admin:Fitdnu12@192.168.167.163:554/stream1"
folder_path = 'VinhShindo/vector_data'

conn = psycopg2.connect(
    host="localhost",
    database="diemdanh",
    user="face",
    password="face",
    port="5430",
)
cur = conn.cursor()

def cleanup():
    print("Dọn dẹp tài nguyên... Đóng kết nối cơ sở dữ liệu.")
    cur.close()
    conn.close()

atexit.register(cleanup)

@app.route('/')
def index():
    return render_template('trangchu.html')


@app.route('/student')
def student():
    cur.execute("SELECT * FROM sinhvien")
    student_info = cur.fetchall()
    return render_template('student.html', student_info=student_info)

@app.route('/recognition', methods=['GET', 'POST'])
def recognition():
    global SESSION_CODE
    cur.execute('SELECT macahoc FROM cahoc')
    ma_ca_hoc = cur.fetchall()

    if request.method == 'POST':
        SESSION_CODE = request.json.get('session_code')
        print(f"Đã nhận mã ca học: {SESSION_CODE}")
        return jsonify({"message": "Nhận mã ca học thành công!", "session_code": SESSION_CODE})

    return render_template('recognition.html', ma_ca_hoc=ma_ca_hoc)

@app.route('/subject')
def subject():
    cur.execute('select * from monhoc')
    subject_list = cur.fetchall()

    cur.execute('''
        select sv_ch.masv, cahoc.mamh from cahoc
        inner join sv_ch on cahoc.macahoc = sv_ch.macahoc
    ''')
    student_subject = cur.fetchall()

    cur.execute('select magiangvien, mamh from cahoc')
    teacher_subject = cur.fetchall()
    return render_template('subject.html', subject_list=subject_list, student_subject=student_subject, teacher_subject=teacher_subject)

def read_ebVector_data(file_eb_path):
    return np.loadtxt(file_eb_path)

def check_simalar_face(embedding_vector, embeddings_dict, threshold):
    embedding_vector = embedding_vector.reshape(1, -1)
    embeddings_array = np.array(list(embeddings_dict.values()))

    cosine_similarities = np.dot(embeddings_array, embedding_vector.T) / (
        np.linalg.norm(embeddings_array, axis=1)[:, None] * np.linalg.norm(embedding_vector)
    )

    cosine_similarities = cosine_similarities.flatten()

    similar_items = {
        key: similarity
        for key, similarity in zip(embeddings_dict.keys(), cosine_similarities)
        if similarity > threshold
    }

    if similar_items:
        max_key = max(similar_items, key=similar_items.get)
        max_similarity = similar_items[max_key]
        return max_key, max_similarity
    
    return None, 0

def time_to_datetime(time_obj):
    return datetime.combine(datetime.today(), time_obj)

def register_student(cur, conn, student_info, ch):
    cur.execute("SELECT * FROM sv_ch")
    rows = cur.fetchall()

    cur.execute("SELECT * FROM cahoc")
    rs = cur.fetchall()

    for row in rows:
        if row[0] == int(student_info["student_id"]) and row[1] == ch:
            for r in rs:
                if row[1] == r[0]:
                    timestamp_student = datetime.strptime(student_info["timestamp"], "%H:%M:%S").time()
                    start_time = r[1]
                    end_time = r[2]

                    total_duration = (time_to_datetime(end_time) - time_to_datetime(start_time)).seconds / 60
                    final_period_start = (time_to_datetime(end_time) - timedelta(minutes=10)).time()

                    status_first = ""
                    status_final = "Chưa điểm danh"
                    note = ""

                    time_in = (time_to_datetime(timestamp_student) - time_to_datetime(start_time)).seconds / 60

                    check_query = """
                        SELECT tt, thoigianddra FROM diemdanh 
                        WHERE masv = %s 
                        AND macahoc = %s 
                        AND ngay = CURRENT_DATE
                    """
                    cur.execute(check_query, (row[0], row[1]))
                    existing_record = cur.fetchone()

                    if start_time <= timestamp_student <= end_time:
                        if time_in <= 10:
                            status_first = "Đi học"
                        elif time_in <= 50:
                            minutes_late = round(time_in)
                            status_first = f"Đi muộn {minutes_late} phút"
                        elif time_in <= total_duration and timestamp_student < final_period_start:
                            minutes_late = round(time_in)
                            status_first = f"Đi muộn {minutes_late} phút"
                            note = "Điểm danh bổ sung bởi giảng viên"
                        elif timestamp_student >= final_period_start:
                            status_first = "Vắng"
                            status_final = "Đi học"
                            note = "Điểm danh lần 2 trong 10 phút cuối"
                    else:
                        status_first = "Vắng"

                    if existing_record:
                        current_status, current_thoigianddra = existing_record
                        current_first = current_status.split(", ")[0] if ", " in current_status else current_status
                        if timestamp_student >= final_period_start and current_thoigianddra is None:
                            status_final = "Đi học"
                            full_status = f"{current_first}, {status_final}"
                            update_query = """
                                UPDATE diemdanh 
                                SET tt = %s, thoigianddra = %s, ghichu = %s
                                WHERE masv = %s AND macahoc = %s AND ngay = CURRENT_DATE
                            """
                            cur.execute(update_query, (full_status, timestamp_student, note, row[0], row[1]))
                            conn.commit()
                            print(f"Đã cập nhật trạng thái và thời gian điểm danh ra cho sinh viên {row[0]}: {full_status}, ghi chú: '{note}'")
                        else:
                            print(f"Sinh viên {row[0]} đã được điểm danh trước đó: {current_status}")
                        return

                    full_status = f"{status_first}, {status_final}"
                    insert_query = """
                        INSERT INTO diemdanh(masv, macahoc, thoigiandd, tt, ghichu, thoigianddra)
                        VALUES(%s, %s, %s, %s, %s, NULL)
                    """
                    cur.execute(insert_query, (row[0], row[1], timestamp_student, full_status, note))
                    conn.commit()
                    print(f"Đã thêm mới bản ghi cho sinh viên {row[0]} vào ngày {datetime.today().date()}: {full_status}, ghi chú: '{note}'")

def ensure_aspect_ratio(image, target_ratio=3/4):
    """Ensure image has target aspect ratio (width/height ~ 3/4) by resizing width."""
    height, width, _ = image.shape
    current_ratio = width / height
    if abs(current_ratio - target_ratio) > 0.01:
        print(f"Original size {width}x{height}, adjusting to 4:3 ratio...")
        new_width = int(height * target_ratio)
        resized_image = cv2.resize(image, (new_width, height))
        return resized_image
    return image

# def generate_frames(session_code):
#     global FACE_INFO_LIST, anti_spoof, image_cropper, detector, model, model_loaded
#     face_info_list = FACE_INFO_LIST
#     eb_dict = {}
#     student_index_map = {}
#     j = 1
#     last_anti_spoof_time = 0

#     if not model_loaded:
#         model_dir = "/hdd1/nckh_face/VinhShindo/resources/anti_spoof_models"
#         # anti_spoof_models = [os.path.join(model_dir, name) for name in os.listdir(model_dir)]
#         anti_spoof_models = [
#         (os.path.join(model_dir, name), *parse_model_name(name))
#         for name in os.listdir(model_dir)
#         ]
#         anti_spoof = AntiSpoofPredict(str(0))
#         image_cropper = CropImage()
#         print("Anti Face models loaded successfully.")

#         detector = insightface.model_zoo.get_model(
#             "/home/nckh/.insightface/models/buffalo_l/det_10g.onnx",
#             providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
#         detector.prepare(ctx_id=1, input_size=(640, 640))

#         model = insightface.model_zoo.get_model(
#             "/home/nckh/.insightface/models/buffalo_l/w600k_r50.onnx",
#             providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
#         model.prepare(ctx_id=1, input_size=(640, 640))
#         print("InsightFace models loaded successfully.")

#         model_loaded = True  

#     for root, dirs, files in os.walk(folder_path):
#         for file in files:
#             file_path = os.path.join(root, file)
#             eb_data = read_ebVector_data(file_path)
#             eb_dict[file.replace(".txt", "")] = eb_data

#     video_capture = VideoCapture(url)
    
#     try:
#         while True:
#             frame = video_capture.read()

#             if frame is None:
#                 continue
            
#             # frame = cv2.resize(frame, (1080, 720))
#             rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             bboxes, kpss = detector.detect(rgb_frame)

#             current_time = time.time()
#             need_anti_spoof = (current_time - last_anti_spoof_time) >= 0.5

#             if need_anti_spoof:
#                 last_anti_spoof_time = current_time

#             draw_list = []
#             for i, bbox in enumerate(bboxes):
#                 color = (255, 215, 0)
#                 # text = "Unkown"
#                 text = []
#                 if len(bbox) == 0:
#                     continue

#                 x1, y1, x2, y2 = map(int, bbox[0:4])
#                 face_width = x2 - x1
#                 # face_height = y2 - y1
                
#                 if face_width >= 100:
#                     x = 400
#                 elif face_width >= 70:
#                     x = 150
#                 elif face_width >= 50:
#                     x = 100
#                 elif face_width >= 30:
#                     x = 75
#                 else:
#                     x = 40

#                 thredhold = max(0.1, min(0.5, 1.0 - (face_width / x)))
#                 text_size = face_width / 100 + 0.05
#                 det_score = bbox[4]
#                 kps = kpss[i] if kpss is not None else None

#                 face = Face(bbox=bbox[0:4], kps=kps, det_score=det_score)
#                 image_bbox = [x1, y1, x2 - x1, y2 - y1]

#                 embedding = model.get(rgb_frame, face).astype(int)
#                 embedding_vector = np.array(embedding)
#                 max_key, simalar_value = check_simalar_face(embedding_vector, eb_dict, thredhold)
#                 is_fake = False
#                 spoof_score = 0

#                 if need_anti_spoof and max_key is not None:
#                     prediction = np.zeros((1, 3))
#                     img_crop = ensure_aspect_ratio(frame, target_ratio=3/4)
#                     for model_path, h_input, w_input, model_type, scale in anti_spoof_models:
#                         param = {
#                             "org_img": img_crop,
#                             "bbox": image_bbox,
#                             "scale": scale,
#                             "out_w": h_input,
#                             "out_h": w_input,
#                             "crop": scale is not None,
#                         }
#                         img = image_cropper.crop(**param)
#                         prediction += anti_spoof.predict(img, model_path)

#                     label = np.argmax(prediction)
#                     spoof_score = prediction[0][label] / 2
#                     if label != 1:
#                         is_fake = True

#                 if max_key is None:
#                     # text = "Unknown"
#                     text = ["Unknown"]
#                     color = (255, 215, 0)
#                 elif is_fake:
#                     # text = f"Fake Face: {spoof_score:.2f}"
#                     text = [f"Fake Face: {spoof_score:.2f}"]
#                     color = (255, 0, 0)      
#                 else:
#                     student_id, student_name, student_class = max_key.split('_')
#                     if student_id not in student_index_map:
#                         student_index_map[student_id] = j
#                         timestamp = datetime.now().strftime("%H:%M:%S")
#                         face_info_list.append({
#                             'student_index': j,
#                             'student_id': student_id,
#                             'student_name': student_name,
#                             'student_class': student_class,
#                             'timestamp': timestamp
#                         })
#                         register_student(cur, conn, face_info_list[j-1], session_code)
#                         j += 1

#                     student_index = student_index_map[student_id]
#                     # text = f"STT: {student_index} - Sim: {simalar_value:.2f}"
#                     text = [f"STT: {student_index}", f"MSV: {student_id}", f"Lop: {student_class}"]
#                     color = (0, 255, 0)

#                 text_size = max(0.5, face_width / 150)
#                 draw_list.append((x1, y1, x2, y2, text, color, text_size))

#             for (x1, y1, x2, y2, text, color, text_size) in draw_list:
#                 # cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, text_size, color, 2)
#                 for i, t in enumerate(text):
#                     cv2.putText(frame, t, (x1, y1 - ((i + 1) * 15)), cv2.FONT_HERSHEY_SIMPLEX, text_size, color, 2)
#                 cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

#             ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
#             if not ret:
#                 continue

#             frame = buffer.tobytes()
#             yield (b'--frame\r\n'
#                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
#     except Exception as e:
#         print(f"Error in generate_frames: {str(e)}")
#         import traceback
#         print(traceback.format_exc())
#         yield (b'--frame\r\n'
#                b'Content-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))[1].tobytes() + b'\r\n')
#     finally:
#         video_capture.release()
#         FACE_INFO_LIST = face_info_list

def generate_frames(session_code):
    global FACE_INFO_LIST, anti_spoof, image_cropper, detector, model, model_loaded
    face_info_list = FACE_INFO_LIST
    eb_dict = {}
    student_index_map = {}
    j = 1
    last_anti_spoof_time = 0

    if not model_loaded:
        model_dir = "/hdd1/nckh_face/VinhShindo/resources/anti_spoof_models"
        anti_spoof_models = [os.path.join(model_dir, name) for name in os.listdir(model_dir)]
        anti_spoof = AntiSpoofPredict(str(0))
        image_cropper = CropImage()
        print("Anti Face models loaded successfully.")

        detector = insightface.model_zoo.get_model(
            "/home/nckh/.insightface/models/buffalo_l/det_10g.onnx",
            providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
        detector.prepare(ctx_id=1, input_size=(640, 640))

        model = insightface.model_zoo.get_model(
            "/home/nckh/.insightface/models/buffalo_l/w600k_r50.onnx",
            providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
        model.prepare(ctx_id=1, input_size=(640, 640))
        print("InsightFace models loaded successfully.")

        model_loaded = True

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            eb_data = read_ebVector_data(file_path)
            eb_dict[file.replace(".txt", "")] = eb_data

    video_capture = VideoCapture(url)

    def process_face(i, bbox, kpss, rgb_frame, frame, need_anti_spoof):
        try:
            if len(bbox) == 0:
                return None

            x1, y1, x2, y2 = map(int, bbox[0:4])
            face_width = x2 - x1
            if face_width >= 100:
                x = 400
            elif face_width >= 70:
                x = 150
            elif face_width >= 50:
                x = 100
            elif face_width >= 30:
                x = 75
            else:
                x = 40

            threshold = max(0.1, min(0.5, 1.0 - (face_width / x)))
            text_size = max(0.5, face_width / 150)
            det_score = bbox[4]
            kps = kpss[i] if kpss is not None else None

            face = Face(bbox=bbox[0:4], kps=kps, det_score=det_score)
            image_bbox = [x1, y1, x2 - x1, y2 - y1]
            embedding = model.get(rgb_frame, face).astype(int)
            embedding_vector = np.array(embedding)
            max_key, sim_val = check_simalar_face(embedding_vector, eb_dict, threshold)

            is_fake = False
            spoof_score = 0
            if need_anti_spoof and max_key is not None:
                prediction = np.zeros((1, 3))
                img_crop = ensure_aspect_ratio(frame, target_ratio=3 / 4)
                for model_path in anti_spoof_models:
                    h_input, w_input, model_type, scale = parse_model_name(os.path.basename(model_path))
                    param = {
                        "org_img": img_crop,
                        "bbox": image_bbox,
                        "scale": scale,
                        "out_w": w_input,
                        "out_h": h_input,
                        "crop": scale is not None,
                    }
                    img = image_cropper.crop(**param)
                    prediction += anti_spoof.predict(img, model_path)
                print(prediction)
                label = np.argmax(prediction)
                spoof_score = prediction[0][label] / 2
                if label != 1:
                    is_fake = True

            if max_key is None:
                text = ["Unknown"]
                color = (255, 215, 0)
            elif is_fake:
                text = [f"Fake Face: {spoof_score:.2f}"]
                color = (255, 0, 0)
            else:
                student_id, student_name, student_class = max_key.split('_')
                if student_id not in student_index_map:
                    nonlocal j
                    student_index_map[student_id] = j
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    face_info_list.append({
                        'student_index': j,
                        'student_id': student_id,
                        'student_name': student_name,
                        'student_class': student_class,
                        'timestamp': timestamp
                    })
                    register_student(cur, conn, face_info_list[j - 1], session_code)
                    j += 1

                student_index = student_index_map[student_id]
                text = [
                    f"Lop: {student_class}",
                    f"MSV: {student_id}",
                    f"STT: {student_index}",
                ]
                color = (0, 255, 0)

            return (x1, y1, x2, y2, text, color, text_size)
        except Exception as e:
            print(f"[Face Thread Error] {e}")
            return None

    try:
        while True:
            frame = video_capture.read()
            if frame is None:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bboxes, kpss = detector.detect(rgb_frame)

            current_time = time.time()
            need_anti_spoof = (current_time - last_anti_spoof_time) >= 0.5
            if need_anti_spoof:
                last_anti_spoof_time = current_time

            draw_list = []
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(process_face, i, bbox, kpss, rgb_frame, frame, need_anti_spoof)
                    for i, bbox in enumerate(bboxes)
                ]
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        draw_list.append(result)

            for (x1, y1, x2, y2, text, color, text_size) in draw_list:
                for i, t_text in enumerate(text):
                    cv2.putText(frame, t_text, (x1, y1 - ((i + 1) * 15)), cv2.FONT_HERSHEY_SIMPLEX, text_size, color, 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ret:
                continue
            frame = buffer.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    except Exception as e:
        print(f"Error in generate_frames: {str(e)}")
        import traceback
        print(traceback.format_exc())
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))[1].tobytes() + b'\r\n')

    finally:
        video_capture.release()
        FACE_INFO_LIST = face_info_list

@app.route('/video_feed')
def video_feed():
    global SESSION_CODE
    return Response(generate_frames(SESSION_CODE), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/face_info')
def face_info():
    global FACE_INFO_LIST
    return jsonify(FACE_INFO_LIST)

def convert_time_to_string(register_list):
    updated_list = []
    for item in register_list:
        item_list = list(item)
        item_list[3] = item_list[3].strftime("%Y-%m-%d")
        if item_list[2]:
            item_list[2] = item_list[2].strftime("%H:%M:%S")
        if item_list[6]:
            item_list[6] = item_list[6].strftime("%H:%M:%S")
        updated_list.append(tuple(item_list))
    return updated_list

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()

        if not data:
            return jsonify({"status": "error", "message": "Invalid or missing JSON data"})

        time_in = data.get('time_in')
        status = data.get('status')
        time_out = data.get('time_out')
        note = data.get('note')
        student_id = data.get('student_id')
        class_id = data.get('class_id')
        date = data.get('date')

        try:
            cur.execute('''UPDATE diemdanh 
                           SET thoigiandd = %s, tt = %s, thoigianddra = %s, ghichu = %s 
                           WHERE masv = %s AND macahoc = %s AND ngay = %s''',
                        (time_in, status, time_out, note, student_id, class_id, date))

            conn.commit()

            cur.execute("SELECT * FROM diemdanh")
            regist_list = cur.fetchall()
            regist_list = convert_time_to_string(regist_list)

            cur.execute('SELECT * FROM cahoc')
            schedule_list = cur.fetchall()
            schedule_list = convert_to_string(schedule_list)

            return jsonify({
                "status": "success",
                "message": "Cập nhật thông tin thành công",
                "regist_list": regist_list,
                "schedule_list": schedule_list
            })
        except Exception as e:
            conn.rollback()
            return jsonify({"status": "error", "message": str(e)})

    else:
        cur.execute("SELECT * FROM diemdanh")
        regist_list = cur.fetchall()
        regist_list = convert_time_to_string(regist_list)

        cur.execute('SELECT * FROM cahoc')
        schedule_list = cur.fetchall()
        schedule_list = convert_to_string(schedule_list)

        return render_template('register.html', regist_list=regist_list, schedule_list=schedule_list)

@app.route('/statistic', methods=['GET'])
def statistic():
    try:
        selected_date = request.args.get('date', datetime.now().strftime("%Y-%m-%d"))
        print(f"Selected date: {selected_date}")

        print("Executing dates query...")
        cur.execute("SELECT DISTINCT ngay FROM diemdanh ORDER BY ngay DESC")
        dates = cur.fetchall()
        print(f"Raw dates: {dates}")
        dates = [date[0].strftime("%Y-%m-%d") for date in dates if date and len(date) > 0]
        print(f"Processed dates: {dates}")

        print("Preparing stats query with date:", selected_date)
        absent_pattern = "Vắng%"
        query = """
            SELECT 
                c.macahoc,
                m.tenmh AS ten_mon_hoc,
                COUNT(DISTINCT sv_ch.masv) AS tong_sv,
                SUM(CASE WHEN d.tt NOT LIKE %s THEN 1 ELSE 0 END) AS co_mat
            FROM diemdanh d
            INNER JOIN cahoc c ON d.macahoc = c.macahoc
            LEFT JOIN monhoc m ON c.mamh = m.mamh
            LEFT JOIN sv_ch ON c.macahoc = sv_ch.macahoc
            WHERE d.ngay = %s
            GROUP BY c.macahoc, m.tenmh
            ORDER BY c.macahoc ASC
        """
        print("Executing stats query with params...")
        cur.execute("SELECT COUNT(*) FROM diemdanh WHERE ngay = %s", (selected_date,))
        if cur.fetchone()[0] == 0:
            print(f"No data found for date: {selected_date}")
            stats_list = []
        else:
            cur.execute(query, (absent_pattern, selected_date))
            stats_list = cur.fetchall()
        print(f"stats_list: {stats_list}")

        total_classes = len(stats_list)
        total_students = 0
        total_present = 0
        total_absent = 0

        processed_stats = []
        for row in stats_list:
            print(f"Processing row: {row}")
            if len(row) >= 4:
                macahoc = row[0]
                ten_mon_hoc = row[1] if row[1] is not None else "Không xác định"
                tong_sv = row[2] if row[2] is not None else 0
                co_mat = row[3] if row[3] is not None else 0
                vang_mat = tong_sv - co_mat
                processed_stats.append((macahoc, ten_mon_hoc, tong_sv, co_mat, vang_mat))
                total_students += tong_sv
                total_present += co_mat
                total_absent += vang_mat
            else:
                print(f"Invalid row format: {row}")

        print("Executing detail query...")
        detail_query = """
            SELECT 
                d.masv,
                sv.hoten,
                d.tt,
                d.macahoc
            FROM diemdanh d
            JOIN sinhvien sv ON d.masv = sv.masv
            WHERE d.ngay = %s
            ORDER BY d.macahoc ASC
        """
        cur.execute(detail_query, (selected_date,))
        detail_list = cur.fetchall()
        print(f"detail_list: {detail_list}")

        return render_template(
            'statistic.html',
            dates=dates,
            stats_list=processed_stats,
            total_classes=total_classes,
            total_students=total_students,
            total_present=total_present,
            total_absent=total_absent,
            detail_list=detail_list,
            selected_date=selected_date
        )

    except Exception as e:
        print(f"Error in statistic: {str(e)}")
        import traceback
        print(traceback.format_exc())
        return render_template(
            'statistic.html',
            dates=[],
            stats_list=[],
            total_classes=0,
            total_students=0,
            total_present=0,
            total_absent=0,
            detail_list=[],
            selected_date=selected_date,
            error=str(e)
        ), 500

def convert_to_string(schedule_list):
    updated_list = []
    for item in schedule_list:
        item_list = list(item)
        item_list[1] = item_list[1].strftime("%H:%M:%S")
        item_list[2] = item_list[2].strftime("%H:%M:%S")
        updated_list.append(tuple(item_list))
    return updated_list

@app.route('/schedule')
def schedule():
    cur.execute('select * from cahoc')
    schedule_list = cur.fetchall()
    schedule_list = convert_to_string(schedule_list)
    return render_template('schedule.html', schedule_list=schedule_list)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
    