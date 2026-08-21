@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run install.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe bombu_windows_client.py
if errorlevel 1 pause
