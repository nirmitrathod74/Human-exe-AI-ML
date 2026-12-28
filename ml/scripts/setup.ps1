# HUMAN.EXE PowerShell Setup Script
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Host "Using uv to create virtual environment..."
    uv venv .venv --python 3.12
    uv pip install --python .venv/Scripts/python.exe -r requirements.txt
} else {
    Write-Host "uv not found; falling back to python -m venv..."
    python -m venv .venv
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    & .\.venv\Scripts\pip.exe install -r requirements.txt
}

Write-Host "Setup complete. Verify with: .\.venv\Scripts\python.exe -m pytest"
