@echo off
cd /d "%~dp0"
setlocal
".venv\Scripts\python.exe" --version >nul 2>&1
if not errorlevel 1 (
    ".venv\Scripts\python.exe" -B run_live_test.py --classic-mic --open
) else (
    rem A relocated Python runtime can leave a broken venv launcher.
    set "PYTHONPATH=%~dp0.venv\Lib\site-packages"
    python -B -c "import sys; assert sys.version_info[:2] == (3, 12); import numpy, onnxruntime" || goto missing
    python -B run_live_test.py --classic-mic --open
)
if errorlevel 1 pause
exit /b
:missing
echo Recreate .venv with Python 3.12 and install requirements.txt.
pause
