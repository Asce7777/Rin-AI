@echo off
rem The one way to start Rin. Everything else (jobs, voice, Discord, the 3D workshop,
rem audio setup, employer sign-in) is inside the app that opens.
setlocal
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
  echo Rin's Python environment is missing. See README.md for setup.
  pause
  exit /b 1
)
start "" "%~dp0.venv\Scripts\pythonw.exe" -m rin_app %*
