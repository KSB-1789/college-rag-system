$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Virtual environment not found at $Python. Create it with: python -m venv `"$ProjectRoot\.venv`""
    exit 1
}
& $Python -m uvicorn main:app --reload --port 8000
