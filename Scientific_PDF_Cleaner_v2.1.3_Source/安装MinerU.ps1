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
    throw "Python 3.10-3.12 was not found. Install Python 3.12 first."
}

$mineruEnv = Join-Path $projectRoot ".mineru-venv"
$mineruPython = Join-Path $mineruEnv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $mineruPython)) {
    Write-Host "Creating an isolated MinerU environment ..."
    & $basePython -m venv $mineruEnv
}
Write-Host "Installing uv ..."
& $mineruPython -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip uv
Write-Host "Installing MinerU. Keep this window open; the package is large."
$env:UV_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
$env:UV_CACHE_DIR = Join-Path $projectRoot ".uv-cache"
& $mineruPython -m uv pip install -U "mineru[all]"
# ONNX Runtime 1.23+ fails to initialize its native DLLs with the VC++
# runtime currently present on this machine. 1.20.1 still supports Python
# 3.12 and has been verified with MinerU 3.4.4 end to end.
& $mineruPython -m uv pip install --force-reinstall "onnxruntime==1.20.1"
$mineruExe = Join-Path $mineruEnv "Scripts\mineru.exe"
if (-not (Test-Path -LiteralPath $mineruExe)) {
    throw "mineru.exe was not created after installation."
}
& $mineruExe --version
if ($LASTEXITCODE -ne 0) {
    throw "MinerU was installed but failed its version check."
}
Write-Host "MinerU installation completed. Models will be downloaded from ModelScope."
