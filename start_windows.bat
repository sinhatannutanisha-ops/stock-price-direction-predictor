@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: setting up. This takes a few minutes...
  python -m venv .venv
  if errorlevel 1 goto nopython
)
.venv\Scripts\python -m pip install -q -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python run.py
pause
exit /b
:nopython
echo Python was not found. Install it from python.org and tick "Add Python to PATH".
pause
exit /b 1
:failed
echo Installing the packages failed. Check your internet connection and try again.
pause
exit /b 1
