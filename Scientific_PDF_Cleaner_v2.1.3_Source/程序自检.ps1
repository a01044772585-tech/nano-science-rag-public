$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$projectPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (Test-Path -LiteralPath $projectPython) {
    $python = $projectPython
} elseif (Test-Path -LiteralPath $bundledPython) {
    $python = $bundledPython
} else {
    throw "Python is missing. Run 1_install first."
}

$env:PYTHONPATH = Join-Path $projectRoot "src"
& $python -m unittest discover -s (Join-Path $projectRoot "tests") -p "test_*.py" -v
if ($LASTEXITCODE -ne 0) {
    throw "Program self-test failed. Review the errors above."
}
Write-Host ""
Write-Host "All program self-tests passed." -ForegroundColor Green
