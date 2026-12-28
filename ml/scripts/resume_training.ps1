# Resume HUMAN.EXE ML pipeline from last completed checkpoint / Optuna study
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
& .\.venv\Scripts\python.exe run_pipeline.py --resume
