$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
conda run --no-capture-output -n MLOPS_Vehicle_Prediction python -m uvicorn app.api:app --host 127.0.0.1 --port 8765
