# 😊 Real-Time Emotion Detection

A real-time facial emotion detection app built with OpenCV, DeepFace, and Streamlit. It captures your webcam feed, detects faces using a Haar Cascade classifier, and predicts the dominant emotion for each face using DeepFace.

---

## Features

- 🎥 Live webcam feed rendered in a Streamlit web UI
- 🧠 Emotion recognition using [DeepFace](https://github.com/serengil/deepface)
- 👤 Face detection via OpenCV's Haar Cascade classifier
- 🏷️ Displays the predicted emotion label above each detected face
- 🛑 Stop button to gracefully end the stream

---

## Detected Emotions

DeepFace can classify the following emotions:

`angry` · `disgust` · `fear` · `happy` · `sad` · `surprise` · `neutral`

---

## Requirements

- Python 3.8 – 3.11
- A working webcam
- Windows / macOS / Linux

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/emotion-detection.git
   cd emotion-detection
   ```

2. **Create and activate a virtual environment** *(recommended)*

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Run the Streamlit app:

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually `http://localhost:8501`) in your browser.

- The webcam feed will start automatically.
- Click **Stop** to end the session.

---

## Configuration

The Haar Cascade XML path is currently hardcoded. Update the path in `app.py` to match your environment:

```python
haar_face_cascade = cv.CascadeClassifier('path/to/haarcascade_frontalface_alt.xml')
```

The XML file ships with OpenCV. To find it automatically at runtime, replace the hardcoded path with:

```python
import cv2 as cv
haar_face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + 'haarcascade_frontalface_alt.xml'
)
```

This makes the path portable across machines and operating systems.

---

## Project Structure

```
emotion-detection/
├── app.py               # Main application
├── requirements.txt     # Python dependencies
└── README.md
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture, face detection, image drawing |
| `deepface` | Emotion analysis via pre-trained models |
| `numpy` | Image array manipulation |
| `streamlit` | Web UI and video frame rendering |
| `matplotlib` | (Available for optional plotting) |
| `tensorflow` / `tf-keras` | Backend for DeepFace models |

---

## Known Issues

- **Slow inference**: DeepFace runs a deep learning model on every frame per face, which can be slow on CPU. Consider analyzing every N-th frame to improve performance.
- **Hardcoded path**: The Haar Cascade path must be updated manually (see Configuration above).
- **Single camera**: Only `VideoCapture(0)` (the default webcam) is supported. Change the index to use a different camera.

---

## License

MIT License. Feel free to use and modify.
