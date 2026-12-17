$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$basePython = $null
if (Get-Command python.exe -ErrorAction SilentlyContinue) {
    $basePython = (Get-Command python.exe).Source
} elseif (Test-Path -LiteralPath $bundledPython) {
    $basePython = $bundledPython
}
if (-not $basePython) {
    throw "没有找到 Python。请先安装 Python 3.11 或 3.12，再重新双击本文件。"
}

if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    Write-Host "正在创建项目独立环境 .venv ..."
    & $basePython -m venv .venv
}
$projectPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
Write-Host "正在从清华镜像安装基础依赖 ..."
& $projectPython -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip
& $projectPython -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e .
Write-Host "安装完成。下一步双击 2_启动RAG.cmd"
