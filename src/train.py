# Computer Vision
import os
import json
import time

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torchvision.models as models
import torch.nn as nn

from tqdm import tqdm


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


log("Starting training script...")

# ----------------------------
# Transforms
# ----------------------------
log("Building image transforms...")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ----------------------------
# Dataset
# ----------------------------
train_path = "data/face_emotions/Train"
test_path  = "data/face_emotions/Test"

log(f"Loading datasets from:\n  Train: {train_path}\n  Test : {test_path}")
train_ds = datasets.ImageFolder(train_path, transform=transform)
test_ds  = datasets.ImageFolder(test_path, transform=transform)

log(f"Classes found ({len(train_ds.classes)}): {train_ds.classes}")
log(f"Train size: {len(train_ds)} | Test size: {len(test_ds)}")

# ----------------------------
# DataLoaders
# ----------------------------
# Windows-safe: num_workers=0 avoids hangs.
BATCH_SIZE = 64
NUM_WORKERS = 0

log(f"Creating DataLoaders (batch_size={BATCH_SIZE}, num_workers={NUM_WORKERS})...")
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# ----------------------------
# Model
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
log(f"Using device: {device}")
if device == "cuda":
    log(f"GPU: {torch.cuda.get_device_name(0)}")

num_classes = len(train_ds.classes)

log("Loading ResNet18 (pretrained ImageNet weights). If it's the first run, it may download weights...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)
log("Model ready.")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 10
log(f"Starting training for {EPOCHS} epochs...")

for epoch in range(1, EPOCHS + 1):
    log(f"Epoch {epoch}/{EPOCHS} - TRAIN phase starting...")
    model.train()
    total_loss = 0.0

    # Progress bar for training
    train_bar = tqdm(train_loader, desc=f"Train {epoch}/{EPOCHS}", leave=False)
    for step, (imgs, labels) in enumerate(train_bar, start=1):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # live updates
        avg_loss = total_loss / step
        train_bar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{avg_loss:.4f}")

    avg_train_loss = total_loss / max(1, len(train_loader))
    log(f"Epoch {epoch}/{EPOCHS} - TRAIN done. Avg loss: {avg_train_loss:.4f}")

    # ----------------------------
    # Evaluation
    # ----------------------------
    log(f"Epoch {epoch}/{EPOCHS} - EVAL phase starting...")
    model.eval()
    correct, total = 0, 0

    eval_bar = tqdm(test_loader, desc=f"Eval  {epoch}/{EPOCHS}", leave=False)
    with torch.no_grad():
        for step, (imgs, labels) in enumerate(eval_bar, start=1):
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            acc = correct / max(1, total)
            eval_bar.set_postfix(acc=f"{acc:.2%}", seen=total)

    test_acc = correct / max(1, total)
    log(f"Epoch {epoch}/{EPOCHS} - EVAL done. Test Acc: {test_acc:.2%}")

    # Summary line for the epoch (easy to read)
    print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Test Acc: {test_acc:.2%}", flush=True)

# ----------------------------
# Save outputs
# ----------------------------
log("Saving model + class names...")
os.makedirs("models", exist_ok=True)

model_path = "models/face_emotions_resnet18.pth"
classes_path = "models/face_emotions_classes.json"

torch.save(model.state_dict(), model_path)
with open(classes_path, "w", encoding="utf-8") as f:
    json.dump(train_ds.classes, f, indent=2)

log(f"Saved model: {model_path}")
log(f"Saved classes: {classes_path}")
log("Training complete ✅")
