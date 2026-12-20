@echo off
"%~dp0..\..\..\.venv\Scripts\python.exe" "%~dp0..\..\..\scripts\preview_rin_rig.py"
if errorlevel 1 pause
