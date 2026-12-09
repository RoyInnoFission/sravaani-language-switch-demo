@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Set up the Python environment using the instructions in README.md.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "playback\live_server.py" --open
