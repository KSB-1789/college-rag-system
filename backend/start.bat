@echo off
cd /d "%~dp0"
set PATH=C:\Users\bhang\ksb\learning\projects\college-rag-system\.venv\Scripts;%PATH%
"C:\Users\bhang\ksb\learning\projects\college-rag-system\.venv\Scripts\python.exe" -m uvicorn main:app --reload --port 8000
