$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$basePython = Join-Path $projectRoot ".retrieval-env\Scripts\python.exe"
$environmentRoot = Join-Path $projectRoot ".dspy-env"
$python = Join-Path $environmentRoot "Scripts\python.exe"
$env:DSPY_CACHEDIR = Join-Path $projectRoot "data\prompt_optimization\cache"

if (-not (Test-Path -LiteralPath $basePython)) {
    throw "缺少科研检索 Python 环境：$basePython"
}
if (-not (Test-Path -LiteralPath $python)) {
    & $basePython -m venv $environmentRoot
    if ($LASTEXITCODE -ne 0) { throw "创建独立 DSPy 环境失败。" }
}
& $python -m pip install --disable-pip-version-check -r (Join-Path $projectRoot "requirements-dspy.txt")
if ($LASTEXITCODE -ne 0) { throw "安装 DSPy 失败。" }
& $python -m pip install --disable-pip-version-check -e $projectRoot --no-deps
if ($LASTEXITCODE -ne 0) { throw "安装本地 RAG 程序失败。" }
& $python -c "import dspy; print('DSPy version:', dspy.__version__)"
if ($LASTEXITCODE -ne 0) { throw "DSPy 导入验证失败。" }
Write-Host "DSPy 独立环境安装完成；现有 RAG 环境未修改。" -ForegroundColor Green
