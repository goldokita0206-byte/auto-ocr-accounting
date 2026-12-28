@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PORT=8001"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

echo [1/4] Checking .venv Python 3.12...
if not exist "%VENV_PY%" (
  echo [ERROR] .venv not found. Run: py -3.12 -m venv .venv
  pause
  exit /b 1
)

echo [2/4] Checking required packages...
"%VENV_PY%" -c "import fastapi, uvicorn, rapidocr_onnxruntime, rapidocr" 2>nul
if errorlevel 1 (
  echo [ERROR] Missing required packages in .venv.
  echo Install with: .venv\Scripts\python.exe -m pip install fastapi uvicorn rapidocr_onnxruntime rapidocr
  pause
  exit /b 1
)

echo [3/4] Checking port %PORT% availability...
netstat -ano | findstr ":%PORT% " | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [WARN] Port %PORT% is already in use. Trying 8002...
  set "PORT=8002"
)

echo [4/4] Starting AutoOCR on http://127.0.0.1:%PORT%/ai_ocr.html
start "" "http://127.0.0.1:%PORT%/ai_ocr.html"
"%VENV_PY%" -m uvicorn main:app --host 127.0.0.1 --port %PORT% --reload
