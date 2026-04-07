$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
python run_experiment.py --config configs/runnable/ipca_best_k5_experiment.yaml
