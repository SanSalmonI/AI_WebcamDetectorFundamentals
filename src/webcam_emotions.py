import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torchvision.models as models


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def preprocess_bgr(frame_bgr):
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    img = img.astype("float32") / 255.0

    x = torch.from_numpy(img).permute(2, 0, 1).contiguous()

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = (x - mean) / std

    return x.unsqueeze(0)


def main():
    root = Path(__file__).resolve().parents[1]

    model_path = root / "models" / "face_emotions_resnet18.pth"
    classes_path = root / "models" / "face_emotions_classes.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")
    if not classes_path.exists():
        raise FileNotFoundError(f"Missing classes json: {classes_path}")

    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    num_classes = len(classes)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")
    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    log("Loading model...")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    log(f"Model loaded. Classes: {classes}")

    log("Opening webcam...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0). Try cv2.VideoCapture(1).")

    window = "Emotion Classifier (q or Esc to quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    log("Warming up...")
    dummy = torch.zeros((1, 3, 224, 224), device=device)
    with torch.no_grad():
        _ = model(dummy)
    log("Warmup done ✅")

    last = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)

            x = preprocess_bgr(frame).to(device)

            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1)[0]
                conf, idx = torch.max(probs, dim=0)
                label = classes[int(idx)]
                conf = float(conf)

                topk = torch.topk(probs, k=min(3, num_classes))
                top3 = [(classes[int(i)], float(p)) for p, i in zip(topk.values, topk.indices)]

            now = time.time()
            inst = 1.0 / max(1e-6, now - last)
            fps = 0.9 * fps + 0.1 * inst
            last = now

            cv2.putText(frame, f"{label} ({conf*100:.1f}%)  FPS:{fps:.1f}", (12, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            y = 70
            for name, p in top3:
                cv2.putText(frame, f"- {name}: {p*100:.1f}%", (12, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                y += 28

            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        log("Closed webcam + windows")


if __name__ == "__main__":
    main()
