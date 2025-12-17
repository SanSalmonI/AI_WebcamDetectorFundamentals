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

```
Final_WebcamApp/
├─ src/
│  ├─ train.py
│  ├─ webcam_emotions.py
│  ├─ split_dataset.py
│  └─ utils.py
├─ data/
│  ├─ face_emotions_raw/
│  └─ face_emotions/
│     ├─ Train/
│     └─ Test/
├─ models/
│  ├─ face_emotions_resnet18.pth
│  └─ face_emotions_classes.json
├─ requirements.txt
├─ run.py
├─ train.bat
├─ webcam.bat
└─ README.md
```

---

## Requirements
- Windows 10/11
- Python **3.10.x**
- NVIDIA GPU (optional but recommended)

---

## Setup (Windows)

From the project root:

```bat
py -3.10 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip setuptools wheel
```

Install PyTorch + TorchVision with CUDA:

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Install project dependencies:

```bat
pip install -r requirements.txt
```

---

## Dataset format

Training expects ImageFolder format:

```
data/face_emotions/Train/Angry/*.jpg
data/face_emotions/Train/Happy/*.jpg
data/face_emotions/Test/Angry/*.jpg
...
```

If you only have raw class folders, place them in:

```
data/face_emotions_raw/<ClassName>/*.jpg
```

Then run:

```bat
python src/split_dataset.py
```

---

## Train

One click:

```bat
train.bat
```

Or manually:

```bat
python src/train.py
```

---

## Run webcam inference

One click:

```bat
webcam.bat
```

Or manually:

```bat
python src/webcam_emotions.py
```

Quit: **q** or **Esc**

---

## Notes for shipping
- Do **not** commit `.venv/`
- Datasets are usually too large for GitHub — this repo ignores `data/`
- This repo may include a baseline model in `models/` so webcam inference works without training

---

## Disclaimer
This is a learning/demo project. “Emotion detection” is not a reliable way to infer a person’s internal state.
