# Final_WebcamApp — Emotion Classifier (PyTorch + OpenCV)

A local computer-vision project that:
- trains a **ResNet18 image classifier** using an ImageFolder dataset, and
- runs **real-time webcam inference** to predict the emotion shown in the camera feed.

This repo is designed to be **portable** on Windows: it runs inside a Python virtual environment (`.venv`) and can be started with one-click `.bat` scripts.

> Note: This is a **classifier**, not a face detector. It predicts based on what it sees in the frame. For best results, keep your face centered, close to the camera, and well-lit.

---

## What it does

### Training
- Loads images from:
  - `data/face_emotions/Train`
  - `data/face_emotions/Test`
- Fine-tunes **ResNet18** (ImageNet pretrained)
- Prints loss + test accuracy per epoch
- Saves:
  - `models/face_emotions_resnet18.pth`
  - `models/face_emotions_classes.json`

### Webcam inference
- Loads the saved model + classes
- Opens the webcam and predicts emotion live
- Shows:
  - top prediction + confidence
  - top-3 predictions
  - FPS
- Quit with **q** or **Esc**

---

## Project structure

