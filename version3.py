import threading
import queue
import cv2
import os
import numpy as np
from datetime import datetime
from datetime import timedelta
from flask import Flask, render_template, Response
from flask import jsonify
import insightface
from insightface.app.common import Face
import psycopg2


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

url = "rtsp://admin:Fitdnu12@192.168.167.163:554/stream1"
folder_path = '/hdd1/nckh_face/VinhShindo/vector_data'
face_info_list = []

app = Flask(__name__, template_folder='/hdd1/nckh_face/VinhShindo/templates')

def read_ebVector_data(file_eb_path):
    return np.loadtxt(file_eb_path)

def check_simalar_face(embedding_vector, embeddings_dict):
    embedding_vector = embedding_vector.reshape(1, -1)
    
    embeddings_array = np.array(list(embeddings_dict.values()))

    cosine_similarities = np.dot(embeddings_array, embedding_vector.T) / (
        np.linalg.norm(embeddings_array, axis=1)[:, None] * np.linalg.norm(embedding_vector)
    )

    cosine_similarities = cosine_similarities.flatten()
    
    similar_items = {
        key: similarity
        for key, similarity in zip(embeddings_dict.keys(), cosine_similarities)
        if similarity > 0.5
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

                    status = ""
                    note = ""  

                    time_in = (time_to_datetime(timestamp_student) - time_to_datetime(start_time)).seconds / 60

                    if start_time <= timestamp_student <= end_time:
                        if time_in <= 10:
                            status = "Đi học"
                        elif time_in <= 50:
                            minutes_late = round(time_in)
                            status = f"Đi muộn {minutes_late} phút"
                        elif timestamp_student >= final_period_start:
                            status = "Đi học"
                        else:
                            if time_in <= total_duration:
                                minutes_late = round(time_in)
                                status = f"Đi muộn {minutes_late} phút"
                                note = "Điểm danh bổ sung bởi giảng viên"
                            else:
                                status = "Vắng"
                    else:
                        status = "Vắng"

                    check_query = f"""
                        SELECT 1 FROM diemdanh 
                        WHERE masv = {row[0]} 
                        AND macahoc = {row[1]} 
                        AND thoigiandd = '{timestamp_student}' 
                        AND ngay = CURRENT_DATE
                        AND tt = '{status}'
                        AND ghichu = '{note}'
                    """
                    cur.execute(check_query)
                    existing_record = cur.fetchone()
                    
                    if existing_record:
                        print(f"Bản ghi đã tồn tại cho sinh viên {row[0]} vào ngày {datetime.today().date()} với trạng thái {status} và ghi chú '{note}'!")
                    else:
                        check_value = f'''
                            SELECT 1 FROM diemdanh 
                            WHERE masv = {row[0]}
                            AND macahoc = {row[1]} 
                            AND ngay = CURRENT_DATE
                        '''
                        
                        cur.execute(check_value)
                        existing_record_value = cur.fetchone()
                        
                        if existing_record_value:
                            print(f"Sinh viên {row[0]} đã được điểm danh trước đó")
                            return
                        
                        insert_query = f'''
                            INSERT INTO diemdanh(masv, macahoc, thoigiandd, tt, ghichu)
                            VALUES({row[0]}, {row[1]}, '{timestamp_student}', '{status}', '{note}')
                        '''
                        cur.execute(insert_query)
                        conn.commit()
                        print(f"Đã thêm mới bản ghi cho sinh viên {row[0]} vào ngày {datetime.today().date()} với trạng thái {status} và ghi chú '{note}'")

def generate_frames():
    global face_info_list
    eb_dict = {}
    student_index_map = {}
    j = 1

    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            eb_data = read_ebVector_data(file_path)
            eb_dict[file.replace(".txt", "")] = eb_data

    detector = insightface.model_zoo.get_model(
        "/home/nckh/.insightface/models/buffalo_l/det_10g.onnx",
        providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
    detector.prepare(ctx_id=1, input_size=(640, 640))
    
    model = insightface.model_zoo.get_model(
        "/home/nckh/.insightface/models/buffalo_l/w600k_r50.onnx",
        providers=['CUDAExecutionProvider'], provider_options=[{"device_id": str(0)}])
    model.prepare(ctx_id=1, input_size=(640, 640))
    
    conn = psycopg2.connect(
        host="localhost",
        database="diemdanh",
        user="face",
        password="face",
        port="5430",
    )
    cur = conn.cursor()

    video_capture = VideoCapture(url)
    
    try:
        while True:
            frame = video_capture.read()
            if frame is None:
                continue
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bboxes, kpss = detector.detect(rgb_frame)
            
            for i, bbox in enumerate(bboxes):
                if len(bbox) == 0:
                    continue

                bb = bbox[0:4]
                det_score = bbox[4]
                kps = kpss[i] if kpss is not None else None
                
                face = Face(bbox=bb, kps=kps, det_score=det_score)
                embedding = model.get(rgb_frame, face).astype(int)
                embedding_vector = np.array(embedding)

                max_key, simalar_value = check_simalar_face(embedding_vector, eb_dict)
                
                if max_key is not None:
                    student_id = "177102" + max_key.split('_')[0]
                    student_name = max_key.split('_')[1]
                    student_class = max_key.split('_')[2]
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    
                    if student_id not in student_index_map:
                        student_index_map[student_id] = j

                        face_info_list.append({
                            'student_index': j,
                            'student_id': student_id,
                            'student_name': student_name,
                            'student_class': student_class,
                            'timestamp': timestamp
                        })

                        register_student(cur, conn, face_info_list[j-1], 1)

                        j += 1
                    
                    student_index = student_index_map[student_id]
                    
                    ma_sinh_vien = f"STT: {student_index}"
                    lop = f"Simalar: {simalar_value:.2f}"
                    
                    cv2.putText(frame, ma_sinh_vien, (int(bbox[0]), int(bbox[1]) - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)  
                    cv2.putText(frame, lop, (int(bbox[0]), int(bbox[1]) - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
                    cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (255, 255, 255), 2)
                
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue

            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        cur.close()
        conn.close()
        video_capture.release()
    
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')  
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/face_info')
def face_info():
    return jsonify(face_info_list)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)