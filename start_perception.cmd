@echo off
cd /d "%~dp0"
if not exist "client\.venv\Scripts\python.exe" goto missing
"client\.venv\Scripts\python.exe" perception_ctl.py up %*
pause
exit /b 0
:missing
echo The client environment is missing. Run these once, then try again:
echo     cd client
echo     python -m venv .venv
echo     .venv\Scripts\pip install -r requirements.txt websockets
pause
exit /b 1
