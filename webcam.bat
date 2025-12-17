@echo off
setlocal

cd /d "%~dp0"
echo [INFO] Project: %cd%

if not exist ".venv\Scripts\python.exe" (
  echo [INFO] Creating venv...
  py -3.10 -m venv .venv || goto :error
)

call ".\.venv\Scripts\activate.bat" || goto :error

echo [INFO] Upgrading pip...
python -m pip install -U pip setuptools wheel || goto :error

echo [INFO] Installing PyTorch + TorchVision (CUDA 12.8)...
python -m pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :error

echo [INFO] Installing project requirements...
python -m pip install -r requirements.txt || goto :error

echo [INFO] Starting webcam emotions app...
python src\webcam_emotions.py
echo [OK] Done.
pause
exit /b 0

:error
echo [ERROR] Something failed. Scroll up to see the error.
pause
exit /b 1
