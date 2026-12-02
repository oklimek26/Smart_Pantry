@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -3.11 -m venv .venv || goto error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
start "Smart Pantry browser" cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:7860"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 7860 --workers 1
exit /b
:error
echo Setup failed. Make sure Python 3.11 is installed and accessible with py -3.11.
pause
