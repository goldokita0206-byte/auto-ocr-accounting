@echo off
cd /d "%~dp0"
set "PY=%~dp0venv\Scripts\python.exe"
"%PY%" -c "import fastapi,uvicorn,cv2,rapidocr_onnxruntime,rapidocr" >nul 2>&1 && goto run
set "PY=%USERPROFILE%\Desktop\ocr_env\Scripts\python.exe"
"%PY%" -c "import fastapi,uvicorn,cv2,rapidocr_onnxruntime,rapidocr" >nul 2>&1 && goto run
echo Setting up. This takes a few minutes...
py -3.12 -m venv .venv
if errorlevel 1 goto failed
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -m pip install fastapi uvicorn numpy opencv-python rapidocr-onnxruntime rapidocr
if errorlevel 1 goto failed
:run
start "" /min cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000/ai_ocr.html"
"%PY%" -m uvicorn main:app --host 127.0.0.1 --port 8000
:failed
echo Stopped. Please copy the messages above.
pause
