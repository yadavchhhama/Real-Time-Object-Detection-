# Real-Time-Object-Detection-
A real-time computer vision project that detects objects through a laptop webcam using YOLO and  recognizes  hand gestures using MediaPipe, all in a single live video stream built with Python and OpenCV.

## Features

- Real-time object detection (person, chair, dog, bottle and 80 COCO classes)
- Bounding boxes with class labels and confidence scores
- Hand tracking with 21 landmarks per hand
- Gesture recognition (fist, one, peace sign, open palm)
- Gesture-based controls (pause/resume detection, take screenshots)
- Live FPS counter

## Tech Stack

| Tool | Purpose |
| Python 3.12+ | Programming language |
| OpenCV | Webcam access, frame processing, drawing |
| Ultralytics YOLO (YOLO11n) | Pretrained object detection model |
| MediaPipe Hands | Hand landmark detection |
| NumPy | Image array handling |

## How It Works

1. OpenCV captures each frame from the webcam.
2. YOLO detects objects and returns boxes, classes and confidence scores.
3. MediaPipe finds the hand and returns 21 landmark points.
4. Custom logic compares landmark positions to count raised fingers and identify the gesture.
5. Results are drawn on the frame and displayed in real time.

