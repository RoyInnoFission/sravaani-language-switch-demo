@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -B run_live_test.py --open
if errorlevel 1 pause
