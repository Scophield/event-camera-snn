param([string]$Python='D:\anaconda3\python.exe')
$ErrorActionPreference='Stop'
$TaskPythonRoot=Split-Path -Parent $Python
$env:PATH="$TaskPythonRoot;$TaskPythonRoot\Library\bin;$TaskPythonRoot\Scripts;"+$env:PATH
$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
Set-Location -LiteralPath $PSScriptRoot
$TaskSteps=@('download_data.py','prepare_data.py','audit_preprocessing.py','test_scientific_invariants.py','operator_audit.py','run_training.py','run_evaluation.py','analyze_results.py')
foreach($TaskStep in $TaskSteps) {
    & $Python -u $TaskStep
    if($LASTEXITCODE -ne 0) { throw "Failed at $TaskStep with exit code $LASTEXITCODE" }
}
