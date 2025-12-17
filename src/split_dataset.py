import os
import random
import shutil
from pathlib import Path

SOURCE = Path("data/face_emotions_raw")
DEST_TRAIN = Path("data/face_emotions/Train")
DEST_TEST  = Path("data/face_emotions/Test")

TEST_RATIO = 0.2   # 20% test, 80% train
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    random.seed(SEED)

    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing: {SOURCE}")

    classes = [p for p in SOURCE.iterdir() if p.is_dir()]
    if not classes:
        raise RuntimeError(f"No class folders found inside {SOURCE}")

    for c in classes:
        (DEST_TRAIN / c.name).mkdir(parents=True, exist_ok=True)
        (DEST_TEST / c.name).mkdir(parents=True, exist_ok=True)

        imgs = [p for p in c.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        if not imgs:
            print(f"[WARN] No images found in {c}")
            continue

        random.shuffle(imgs)
        n_test = max(1, int(len(imgs) * TEST_RATIO))

        test_imgs = imgs[:n_test]
        train_imgs = imgs[n_test:]

        for p in train_imgs:
            shutil.copy2(p, DEST_TRAIN / c.name / p.name)

        for p in test_imgs:
            shutil.copy2(p, DEST_TEST / c.name / p.name)

        print(f"{c.name}: total={len(imgs)} train={len(train_imgs)} test={len(test_imgs)}")

    print("\nDone.")
    print("Train:", DEST_TRAIN)
    print("Test :", DEST_TEST)

if __name__ == "__main__":
    main()
