$ErrorActionPreference = "Stop"
$env:Path = "C:\Users\bhang\ksb\learning\projects\college-rag-system\.venv\Scripts;" + $env:Path
& "C:\Users\bhang\ksb\learning\projects\college-rag-system\.venv\Scripts\python.exe" -m uvicorn main:app --reload --port 8000
