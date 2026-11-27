# Face Detection Using Haar Cascades with OpenCV and Matplotlib

## Aim

To extract a Region of Interest (ROI), detect faces and eyes in static images, and perform labelled real-time face detection using a webcam.

## Software Required

- Python 3.7 or above (use library versions compatible with your Python version)
- OpenCV, NumPy and Matplotlib
- Jupyter Notebook or VS Code

## Installation

```bash
pip install opencv-python numpy matplotlib
```

Place a clear frontal-face image named `face.jpg` in the notebook's working directory, or change the filename in Cell 2. Run the following cells in order. The Haar cascade XML files are included with OpenCV.

## Program

### I. Load and Display Images

#### Cell 1 — Import Libraries

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
```

#### Cell 2 — Load and Display the Grayscale Image

```python
img = cv2.imread('face.jpg', 0)

if img is None:
    raise FileNotFoundError('Unable to load face.jpg. Check the image path.')

plt.figure(figsize=(8, 6))
plt.imshow(img, cmap='gray')
plt.title('Original Grayscale Image')
plt.axis('off')
plt.show()
```

#### Cell 3 — Extract Region of Interest (ROI)

```python
# Example: extract the central region of the image
height, width = img.shape
x1, y1 = width // 4, height // 4
x2, y2 = (3 * width) // 4, (3 * height) // 4

roi = img[y1:y2, x1:x2]

plt.figure(figsize=(6, 5))
plt.imshow(roi, cmap='gray')
plt.title('Extracted Region of Interest')
plt.axis('off')
plt.show()
```

Adjust the coordinates to select a different region of the image.

### II. Load Haar Cascade Classifiers

#### Cell 4 — Load Face and Eye Classifiers

```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

if face_cascade.empty() or eye_cascade.empty():
    raise RuntimeError('Unable to load Haar cascade classifiers.')
```

### III. Perform Face Detection in Images

#### Cell 5 — Define Face Detection Function

```python
def detect_face(image, label=False):
    face_img = image.copy()

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        color = (255, 255, 255)
    else:
        gray = image
        color = 255

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x + w, y + h), color, 10)

        if label:
            cv2.putText(face_img, 'Face', (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return face_img
```

### IV. Perform Eye Detection in Images

#### Cell 6 — Define Eye Detection Function

```python
def detect_eyes(image):
    eye_img = image.copy()

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        color = (255, 255, 255)
    else:
        gray = image
        color = 255

    eyes = eye_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15)
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(eye_img, (x, y), (x + w, y + h), color, 10)

    return eye_img
```

### V. Display Detection Results on Images

#### Cell 7 — Display Detected Faces

```python
face_result = detect_face(img)

plt.figure(figsize=(8, 6))
plt.imshow(face_result, cmap='gray')
plt.title('Face Detection Using Haar Cascade')
plt.axis('off')
plt.show()
```

#### Cell 8 — Display Detected Eyes

```python
eye_result = detect_eyes(img)

plt.figure(figsize=(8, 6))
plt.imshow(eye_result, cmap='gray')
plt.title('Eye Detection Using Haar Cascade')
plt.axis('off')
plt.show()
```

#### Cell 9 — Compare Detection Results

```python
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(face_result, cmap='gray')
plt.title('Face Detection')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(eye_result, cmap='gray')
plt.title('Eye Detection')
plt.axis('off')

plt.tight_layout()
plt.show()
```

### VI. Perform Real-Time Webcam Face Detection

#### Cell 10 — Detect and Label Faces in Video

```python
cap = cv2.VideoCapture(0)

try:
    if not cap.isOpened():
        raise RuntimeError('Unable to open webcam.')

    while True:
        ret, frame = cap.read()

        if not ret:
            print('Unable to read webcam frame.')
            break

        frame = detect_face(frame, label=True)
        cv2.imshow('Real-Time Face Detection', frame)

        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
```

Run Cell 10 in a local desktop Python environment with webcam access. Click the OpenCV window and press ESC to stop. Hosted notebook environments may not support webcam access or OpenCV GUI windows.

## Expected Output

1. Original grayscale image.
2. Extracted region of interest.
3. White rectangles around detected faces.
4. White rectangles around detected eyes.
5. Side-by-side comparison of detection results.
6. Live webcam video with face rectangles and labels.

## Result

The program is designed to extract an ROI, detect faces and eyes in static images using Haar Cascade classifiers, and detect and label faces in real-time webcam video. Detection quality depends on image clarity, lighting and face orientation.
