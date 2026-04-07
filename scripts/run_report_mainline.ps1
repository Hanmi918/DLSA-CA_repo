$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
python run_suite.py --config configs/runnable/report_mainline_suite.yaml
