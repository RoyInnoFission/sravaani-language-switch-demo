@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -B -u run_live_test.py --language-json --port 18258 --open
if errorlevel 1 pause
