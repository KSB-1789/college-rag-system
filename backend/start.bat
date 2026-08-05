@echo off
cd /d "%~dp0"
set "PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Virtual environment not found at "%~dp0..\.venv"
    echo Create it with: python -m venv "%~dp0..\.venv"
    exit /b 1
)
"%PYTHON%" -m uvicorn main:app --reload --port 8000
