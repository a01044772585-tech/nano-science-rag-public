$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$projectPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (Test-Path -LiteralPath $projectPython) {
    $taskPython = $projectPython
} elseif (Test-Path -LiteralPath $bundledPython) {
    $taskPython = $bundledPython
    $env:PYTHONPATH = Join-Path $projectRoot "src"
} else {
    throw "尚未安装环境。请先双击 1_安装环境.cmd"
}

& $taskPython -m chiral_rag serve --open-browser
