$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtimeRoot = Join-Path $env:USERPROFILE "Documents\ScientificPdfRetrievalRuntime"
$runtimePython = Join-Path $runtimeRoot "Scripts\python.exe"
$projectLink = Join-Path $projectRoot ".retrieval-env"

Write-Host "[1/4] 准备独立检索环境：$runtimeRoot"
if (-not (Test-Path -LiteralPath $runtimePython)) {
    $candidates = @(
        (Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"),
        "python.exe"
    )
    $basePython = $candidates | Where-Object { Get-Command $_ -ErrorAction SilentlyContinue } | Select-Object -First 1
    if (-not $basePython) { throw "找不到 Python 3.10+，请先安装 Python。" }
    & $basePython -m venv $runtimeRoot
}

Write-Host "[2/4] 安装 Windows CPU 版 PyTorch"
& $runtimePython -m pip install --upgrade pip
& $runtimePython -m pip install "torch==2.5.1+cpu" --index-url https://download.pytorch.org/whl/cpu

Write-Host "[3/4] 安装检索依赖与本项目"
& $runtimePython -m pip install -r (Join-Path $projectRoot "requirements-retrieval.txt")
& $runtimePython -m pip install -e $projectRoot

Write-Host "[4/4] 建立项目运行入口"
if (Test-Path -LiteralPath $projectLink) {
    $item = Get-Item -LiteralPath $projectLink -Force
    if ($item.LinkType -eq "Junction" -or $item.LinkType -eq "SymbolicLink") {
        Remove-Item -LiteralPath $projectLink -Force
    } elseif ($item.FullName -ne $runtimeRoot) {
        throw "$projectLink 已存在且不是链接，请手动确认后再运行。"
    }
}
if (-not (Test-Path -LiteralPath $projectLink)) {
    New-Item -ItemType Junction -Path $projectLink -Target $runtimeRoot | Out-Null
}
Write-Host "检索环境安装完成。下一步双击 8_增量构建检索数据库.cmd。" -ForegroundColor Green

