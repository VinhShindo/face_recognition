# Face Recognition Project

Dự án nhận diện khuôn mặt sử dụng Python, OpenCV và face_recognition.

Pipeline:
1. Thu thập dữ liệu khuôn mặt
2. Encode khuôn mặt (training)
3. Lưu file embeddings
4. Nhận diện realtime

---

# 1. Cài đặt

## Clone repo

git clone https://github.com/VinhShindo/face_recognition.git
cd face_recognition

## Tạo môi trường ảo

Windows:
python -m venv venv
venv\Scripts\activate

Linux/Mac:
python3 -m venv venv
source venv/bin/activate

## Cài thư viện

pip install -r requirements.txt

Nếu lỗi:
pip install cmake
pip install dlib
pip install face_recognition
pip install opencv-python

---

# 2. Cấu trúc thư mục

face_recognition/
│
├── dataset/
│   ├── person1/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │
│   ├── person2/
│
├── capture_dataset.py
├── encode_faces.py
├── recognize.py
├── encodings.pickle
└── README.md

---

# 3. Bước 1 — Thu thập dữ liệu

python capture_dataset.py

- Mở webcam
- Nhấn S để lưu ảnh
- Nhấn Q để thoát

Ảnh lưu tại:

dataset/<ten_nguoi>/

Khuyến nghị:
- 20–50 ảnh / người
- nhiều góc mặt
- ánh sáng khác nhau

---

# 4. Bước 2 — Encode khuôn mặt

python encode_faces.py

Script sẽ:
- đọc dataset
- detect face
- encode 128D
- lưu encodings.pickle

---

# 5. Bước 3 — Nhận diện realtime

python recognize.py

Script sẽ:
- load encodings
- mở webcam
- detect face
- so sánh embedding
- hiển thị tên

---

# 6. Logic hệ thống

dataset → encode → pickle → recognize

---

# 7. Điều chỉnh độ chính xác

Trong recognize.py:

tolerance = 0.5

0.6 default  
0.5 tốt  
0.4 chặt hơn  

---

# 8. Requirements

Python >= 3.8

Libraries:
- face_recognition
- dlib
- opencv-python
- numpy
- imutils

---

# Author

VinhShindo
