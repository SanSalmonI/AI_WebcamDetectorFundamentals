from __future__ import annotations

import os
import sys
import subprocess
from pathlib import Path


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", flush=True)
    raise SystemExit(code)


def ok(msg: str) -> None:
    print(f"[OK] {msg}", flush=True)


def info(msg: str) -> None:
    print(f"[INFO] {msg}", flush=True)


def check_required_paths(root: Path) -> None:
    data_root = root / "data"
    models_root = root / "models"
    src_root = root / "src"

    # Basic folders
    if not src_root.exists():
        die(f"Missing folder: {src_root}")
    ok(f"Found folder: {src_root}")

    if not data_root.exists():
        die(f"Missing folder: {data_root}")
    ok(f"Found folder: {data_root}")

    if not models_root.exists():
        info(f"Folder not found (will be created after training): {models_root}")
    else:
        ok(f"Found folder: {models_root}")

    # Dataset folders required for training
    train_dir = data_root / "face_emotions" / "Train"
    test_dir  = data_root / "face_emotions" / "Test"

    if not train_dir.exists():
        die(f"Missing dataset folder: {train_dir}\nDid you run src/split_dataset.py?")
    ok(f"Found dataset folder: {train_dir}")

    if not test_dir.exists():
        die(f"Missing dataset folder: {test_dir}\nDid you run src/split_dataset.py?")
    ok(f"Found dataset folder: {test_dir}")

    # Ensure there are class subfolders
    train_classes = [p for p in train_dir.iterdir() if p.is_dir()]
    test_classes = [p for p in test_dir.iterdir() if p.is_dir()]
    if not train_classes:
        die(f"No class folders inside: {train_dir}")
    if not test_classes:
        die(f"No class folders inside: {test_dir}")

    ok(f"Train classes: {[p.name for p in train_classes]}")
    ok(f"Test classes : {[p.name for p in test_classes]}")


def run_train(root: Path) -> int:
    train_script = root / "src" / "train.py"
    if not train_script.exists():
        die(f"Missing training script: {train_script}")

    info("Starting training: python src/train.py")
    return subprocess.call([sys.executable, str(train_script)], cwd=str(root))


def main() -> int:
    root = Path(__file__).resolve().parent
    info(f"Project root: {root}")

    # venv reminder (doesn't block, just helps)
    if os.environ.get("VIRTUAL_ENV"):
        ok(f"Virtualenv active: {os.environ.get('VIRTUAL_ENV')}")
    else:
        info("Virtualenv not detected. If you get import errors, activate it:")
        info(r"  .\.venv\Scripts\activate")

    check_required_paths(root)

    cmd = (sys.argv[1].lower() if len(sys.argv) > 1 else "train")
    if cmd == "train":
        return run_train(root)

    print("Usage:")
    print("  python run.py train")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
