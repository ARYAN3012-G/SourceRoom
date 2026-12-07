$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    python -m venv .venv
    & .venv/Scripts/python.exe -m pip install -r requirements.txt
}
& .venv/Scripts/python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
