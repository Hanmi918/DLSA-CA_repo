$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
python run_experiment.py --config configs/runnable/ca2_best_k10_experiment.yaml
