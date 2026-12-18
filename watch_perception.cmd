@echo off
cd /d "%~dp0"
"client\.venv\Scripts\python.exe" perception_ctl.py watch %*
pause
