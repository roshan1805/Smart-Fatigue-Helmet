# setup_local_env.ps1
# Recreate virtual environments for the local machine.
# The bundled venvs reference C:\Users\HP\... which does not exist here.
#
# Prerequisites: Python 3.11+ must be installed.
# Usage:   .\setup_local_env.ps1
#          (Run from the ABC\ directory)

$ErrorActionPreference = 'Stop'

# Detect a working Python 3.11+ interpreter
$python = $null
foreach ($candidate in @('py -3.11', 'py -3', 'python3', 'python')) {
    try {
        $ver = & ($candidate.Split(' ')[0]) @($candidate.Split(' ') | Select-Object -Skip 1) --version 2>&1
        if ($ver -match 'Python 3\.(\d+)' -and [int]$Matches[1] -ge 11) {
            $python = $candidate
            break
        }
    } catch {}
}
if (-not $python) {
    Write-Error "Python 3.11+ not found. Install it from https://www.python.org/downloads/"
    exit 1
}
Write-Host "Using: $python" -ForegroundColor Green

# --- Server virtual environment (for running the FastAPI server) ---
Write-Host "`n=== Creating server-venv ===" -ForegroundColor Cyan
if (Test-Path '.\.validation_tools\server-venv') {
    Remove-Item '.\.validation_tools\server-venv' -Recurse -Force
}
& ($python.Split(' ')[0]) @($python.Split(' ') | Select-Object -Skip 1) -m venv .\.validation_tools\server-venv
& '.\.validation_tools\server-venv\Scripts\python.exe' -m pip install --upgrade pip -q
& '.\.validation_tools\server-venv\Scripts\python.exe' -m pip install -r eye_state_server\requirements.txt -q
& '.\.validation_tools\server-venv\Scripts\python.exe' -m pip install -r eye_state_server\requirements-dev.txt -q
& '.\.validation_tools\server-venv\Scripts\python.exe' -m pip check
Write-Host "server-venv ready." -ForegroundColor Green

# --- Model virtual environment (for model validation with PyTorch) ---
Write-Host "`n=== Creating model-venv ===" -ForegroundColor Cyan
if (Test-Path '.\.validation_tools\model-venv') {
    Remove-Item '.\.validation_tools\model-venv' -Recurse -Force
}
& ($python.Split(' ')[0]) @($python.Split(' ') | Select-Object -Skip 1) -m venv .\.validation_tools\model-venv
& '.\.validation_tools\model-venv\Scripts\python.exe' -m pip install --upgrade pip -q
& '.\.validation_tools\model-venv\Scripts\python.exe' -m pip install -r eye_state_server\requirements.txt -q
& '.\.validation_tools\model-venv\Scripts\python.exe' -m pip install psutil -q
& '.\.validation_tools\model-venv\Scripts\python.exe' -m pip check
Write-Host "model-venv ready." -ForegroundColor Green

Write-Host "`n=== All environments created successfully ===" -ForegroundColor Green
Write-Host "Run the server:"
Write-Host "  .\.validation_tools\server-venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1"
Write-Host "Run tests:"
Write-Host "  .\.validation_tools\server-venv\Scripts\python.exe -m unittest discover -s eye_state_server -v"
