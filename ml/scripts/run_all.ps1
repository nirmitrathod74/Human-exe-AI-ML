# Run full HUMAN.EXE ML pipeline end-to-end
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv\Scripts\python.exe run_pipeline.py --all
