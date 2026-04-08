# Face Recognition System

## 📌 Introduction

This project is a **Face Recognition System** built using Python, OpenCV, and the `face_recognition` library.
It can detect and recognize human faces from:

* Images
* Videos
* Webcam (real-time)

The system uses deep learning-based face embeddings to identify individuals with high accuracy.

---

## 🚀 Features

* Detect faces in images and videos
* Recognize known faces using trained dataset
* Real-time face recognition via webcam
* Store and load face encodings for faster processing
* Support multiple faces in a single frame

---

## 🧠 Technologies Used

* Python
* OpenCV
* face_recognition (dlib-based)
* NumPy
* Pickle (for saving encodings)

---

## ⚙️ How It Works

1. **Collect Dataset**

   * Store images of known people in dataset folders

2. **Encode Faces**

   * Convert faces into 128-dimension vectors (embeddings)

3. **Train Model**

   * Use KNN (or distance comparison) to classify faces

4. **Recognition**

   * Compare input face with stored encodings
   * Output name if matched, otherwise "Unknown"

---

## 📂 Project Structure

```
face_recognition/
│── dataset/                # Training images
│── dataset_webcam/         # Webcam captured dataset
│── image_test/             # Test images
│── video_test/             # Test videos
│── webcam_test/            # Webcam output
│
│── Face_Recognition_image.py
│── Face_Recognition_video.py
│── Face_Recognition_webcam.py
│
│── Face_Recognition.ipynb
│── encodings.pickle
│── encodings_webcam.pickle
│── README.md
```

---

## 🔧 Installation

### 1. Clone repository

```
git clone https://github.com/VinhShindo/face_recognition.git
cd face_recognition
```

### 2. Install dependencies

```
pip install opencv-python
pip install face_recognition
pip install numpy
```

---

## ▶️ Usage

### Run with image

```
python Face_Recognition_image.py
```

### Run with video

```
python Face_Recognition_video.py
```

### Run with webcam

```
python Face_Recognition_webcam.py
```

---

## 📸 Demo

* Detect and recognize faces in real-time
* Draw bounding box around detected faces
* Display name of recognized person

---

## 📊 Model Details

* Uses pre-trained deep learning model from `face_recognition`
* Generates **128-d face embeddings**
* Classification based on distance / KNN

---

## ⚡ Advantages

* Easy to use and implement
* Works in real-time
* No need to train deep model from scratch
* Lightweight and fast

---

## ⚠️ Limitations

* Accuracy depends on dataset quality
* Sensitive to lighting and angle
* Not optimized for large-scale deployment

---

## 🔮 Future Improvements

* Improve accuracy with more data
* Integrate database (MySQL / Firebase)
* Deploy as web app (Flask / Django)
* Add face mask detection / emotion recognition

---

## 👨‍💻 Author

* Vinh Shindo

---

## 📄 License

This project is for educational purposes.
