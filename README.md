```md
# Final_WebcamApp — Emotion Classifier (PyTorch + OpenCV)

A simple, local computer-vision project that:
1) trains a **ResNet18 image classifier** on a folder-based dataset (ImageFolder format), and  
2) runs **real-time webcam inference** to predict the emotion shown in the camera feed.

This repo is designed to be **portable**: it runs inside a Python virtual environment (`.venv`), installs dependencies from `requirements.txt`, and provides Windows `.bat` scripts to make training + webcam runs easy.

> Note: This is a **classifier**, not a face detector. It predicts based on the image it sees (usually the full frame). For best results, put your face centered and close to the camera, with good lighting.

---

## What it does

### Training
- Loads images from `data/face_emotions/Train` and `data/face_emotions/Test`
- Fine-tunes **ResNet18** (pretrained on ImageNet)
- Prints loss + test accuracy per epoch
- Saves:
  - `models/face_emotions_resnet18.pth`
  - `models/face_emotions_classes.json`

### Webcam inference
- Loads the saved model + classes
- Opens the webcam and predicts emotion live
- Displays:
  - top prediction + confidence
  - top-3 predictions
  - FPS
- Quit with **q** or **Esc**

---

## Project structure

```

Final_WebcamApp/
├─ src/
│  ├─ train.py              # training script (ResNet18 fine-tuning)
│  ├─ webcam_emotions.py    # webcam inference (emotion classifier)
│  ├─ split_dataset.py      # optional: create Train/Test split from raw folders
│  └─ utils.py              # (optional helpers)
├─ data/
│  ├─ face_emotions_raw/    # original downloaded dataset (class folders)
│  └─ face_emotions/
│     ├─ Train/             # ImageFolder format
│     └─ Test/
├─ models/
│  ├─ face_emotions_resnet18.pth
│  └─ face_emotions_classes.json
├─ requirements.txt
├─ run.py                   # simple runner / checks (optional)
├─ train.bat                # one-click training (Windows)
├─ webcam.bat               # one-click webcam inference (Windows)
└─ README.md

````

---

## Requirements

- Windows 10/11
- Python **3.10.x**
- NVIDIA GPU (optional, but recommended)  
  - If CUDA is available, training/inference will use GPU automatically.

---

## Setup (Windows)

From the project root:

```bat
py -3.10 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -U pip setuptools wheel
````

Install PyTorch + TorchVision with CUDA (recommended):

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Install project dependencies:

```bat
pip install -r requirements.txt
```

---

## Dataset format

Training expects **ImageFolder** format:

```
data/face_emotions/Train/Angry/*.jpg
data/face_emotions/Train/Happy/*.jpg
...
data/face_emotions/Test/Angry/*.jpg
...
```

If you only have the raw folders (no Train/Test split), place them in:

```
data/face_emotions_raw/<ClassName>/*.jpg
```

Then run:

```bat
python src/split_dataset.py
```

---

## Train the model

Option A — one click:

```bat
train.bat
```

Option B — manual:

```bat
python src/train.py
```

Outputs will be saved to:

* `models/face_emotions_resnet18.pth`
* `models/face_emotions_classes.json`

---

## Run the webcam emotion classifier

Option A — one click:

```bat
webcam.bat
```

Option B — manual:

```bat
python src/webcam_emotions.py
```

Quit:

* Press **q** or **Esc**

---

## Shipping notes (portability)

* Do **not** commit `.venv/` to GitHub.
* Large datasets and `.pth` model weights are usually too big for normal git.

  * Recommended: keep `data/` and `models/*.pth` out of git, or use Git LFS.
* PyTorch may download pretrained weights on first run (stored in your user cache). That’s normal.

---

## Limitations / Disclaimer

This is a learning project and a baseline classifier:

* It does **not** detect faces; it classifies whatever is in the frame.
* Results depend heavily on lighting, camera quality, distance to face, and dataset bias.
* “Emotion detection” is not a reliable measure of a person’s internal state—treat it as a demo, not a truth machine.

---

## License

Add a license if you plan to make this public (e.g., MIT).

```

If you want, paste your *actual* filenames (`dir src` + `dir models`) and I’ll adjust the README so it matches your repo exactly (and doesn’t mention files you’re not using).
::contentReference[oaicite:0]{index=0}
```
