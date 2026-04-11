
# 🎯 Face Recognition Attendance System
### InsightFace + Anti-Spoofing + Flask + PostgreSQL

![Python](https://img.shields.io/badge/Python-3.9-blue)
![InsightFace](https://img.shields.io/badge/InsightFace-Embedding-green)
![Flask](https://img.shields.io/badge/Flask-WebUI-black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-blue)
![Status](https://img.shields.io/badge/Status-Working-success)

---

# 📌 Giới thiệu

Dự án này là hệ thống **nhận diện khuôn mặt + chống giả mạo + điểm danh realtime** sử dụng:

- 🎯 InsightFace (Face Embedding 512D)
- 🛡️ Anti-spoofing (chống ảnh/video giả)
- 🌐 Flask Web UI quản lý điểm danh
- 🗄️ PostgreSQL database
- ⚡ Realtime camera RTSP / Webcam
- 📊 Cosine similarity matching

Pipeline thực tế của repo này:

```
DATASET → EXTRACT VECTOR → CONCAT VECTOR → LOAD VECTOR → REALTIME RECOGNITION → ANTI-SPOOF → DATABASE
```

---

# 🧠 Sơ đồ kiến trúc hệ thống

```
        Camera / Dataset
              │
              ▼
        Face Detection
          (InsightFace)
              │
              ▼
        Face Embedding
             512D
              │
              ▼
        Vector Database
              │
              ▼
      Real-time Recognition
              │
              ▼
        Anti Spoof Check
              │
              ▼
         Attendance Web
              │
              ▼
           PostgreSQL
```

---

# 🎬 Video kết quả test

Thêm video demo vào thư mục:

```
demo/demo.mp4
```

Hoặc nhúng youtube:

```
https://youtube.com/your-demo
```

Demo nên gồm:

- ✅ nhận diện đúng người
- ✅ reject unknown
- ✅ reject fake face
- ✅ realtime detection
- ✅ lưu database điểm danh

---

# 📁 Cấu trúc project

```
face_recognition/
│
├── read_image_vector.py        # tạo vector từ ảnh
├── concat_eb_vector.py         # gộp vector nhiều ảnh
├── version3.py                 # nhận diện realtime (RTSP)
├── qlsv.py                     # web quản lý + điểm danh
├── recog_fake_face_3.py        # anti spoof test
├── fine_tune_checkFake.py      # train anti spoof
├── gen_db.py                   # tạo dữ liệu DB mẫu
│
├── image/                      # dataset ảnh gốc
├── vector_data/                # vector sau khi encode
└── static/
```

---

# ⚙️ Cài đặt môi trường

## Python

Khuyến nghị:

```
Python 3.9
```

## Cài thư viện

```
pip install opencv-python
pip install numpy
pip install insightface
pip install onnxruntime-gpu
pip install scikit-learn
pip install flask
pip install psycopg2-binary
pip install torch torchvision
```

---

# 🤖 Download model InsightFace

Project sử dụng model:

```
buffalo_l
```

Thư mục:

```
~/.insightface/models/buffalo_l/
```

Nếu chưa có:

```
python -c "import insightface; insightface.app.FaceAnalysis().prepare(ctx_id=0)"
```

---

# 📸 Bước 1 — Thu thập dữ liệu khuôn mặt

Tạo thư mục:

```
image/
```

Ví dụ:

```
image/
    1771020189/
        1.jpg
        2.jpg
    1771020545/
        1.jpg
        2.jpg
```

Quy tắc:

- folder name = ID người
- mỗi folder nhiều ảnh

Khuyến nghị:

- 10–30 ảnh / người
- nhiều góc mặt
- ánh sáng khác nhau
- không đeo khẩu trang

---

# 🚀 Bước 2 — Extract vector

Chạy:

```
python read_image_vector.py
```

Output:

```
vector_data/
    1771020189/
        img1.txt
        img2.txt
```

---

# 🚀 Bước 3 — Gộp vector

Chạy:

```
python concat_eb_vector.py
```

Output:

```
vector_data/
    1771020189.txt
    1771020545.txt
```

---

# 🛡️ Bước 4 — Anti spoof test

```
python recog_fake_face_3.py
```

Model:

```
MiniFASNet
```

---

# 🎥 Bước 5 — Nhận diện realtime

File:

```
version3.py
```

Chỉnh RTSP:

```
url = "rtsp://user:pass@ip:554/stream1"
```

Chạy:

```
python version3.py
```

Pipeline:

1. load vector_data  
2. detect face  
3. anti spoof check  
4. cosine similarity  
5. return ID  

---

# 🌐 Web điểm danh

```
python qlsv.py
```

```
http://localhost:5000
```

Chức năng:

- realtime recognition
- attendance
- database save
- thống kê

---

# 🗄️ Database PostgreSQL

Cấu hình:

```
conn = psycopg2.connect(
    host="localhost",
    database="diemdanh",
    user="face",
    password="face",
    port="5430",
)
```

Tạo dữ liệu:

```
python gen_db.py
```

---

# 📈 Công thức nhận diện

```
Cosine similarity > 0.5
```

Có thể chỉnh trong:

```
version3.py
```

---

# 🔁 Pipeline tổng

1. Thu thập ảnh  
2. read_image_vector.py  
3. concat_eb_vector.py  
4. version3.py  
5. qlsv.py  

---

# 🧪 Train Anti Spoof

```
python fine_tune_checkFake.py
```

---

# 👨‍💻 Author

VinhShindo
