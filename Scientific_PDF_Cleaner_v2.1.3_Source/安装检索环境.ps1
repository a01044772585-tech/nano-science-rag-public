$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$runtimeRoot = Join-Path $projectRoot ".retrieval-env"
$runtimePython = Join-Path $runtimeRoot "Scripts\python.exe"

Write-Host "[1/4] 准备独立检索环境：$runtimeRoot"
if (-not (Test-Path -LiteralPath $runtimePython)) {
    $candidates = @(
        (Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"),
        "python.exe"
    )
    $basePython = $candidates | Where-Object { Get-Command $_ -ErrorAction SilentlyContinue } | Select-Object -First 1
    if (-not $basePython) { throw "找不到 Python 3.10+，请先安装 Python。" }
    & $basePython -m venv $runtimeRoot
    if ($LASTEXITCODE -ne 0) { throw "创建虚拟环境失败" }
}

Write-Host "[2/4] 安装 Windows CPU 版 PyTorch"
& $runtimePython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "安装失败，请查看上面的 pip 错误" }
& $runtimePython -m pip install "torch==2.5.1+cpu" --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "安装失败，请查看上面的 pip 错误" }

Write-Host "[3/4] 安装检索依赖与本项目"
& $runtimePython -m pip install -r (Join-Path $projectRoot "requirements-retrieval.txt")
if ($LASTEXITCODE -ne 0) { throw "安装失败，请查看上面的 pip 错误" }
& $runtimePython -m pip install -e $projectRoot
if ($LASTEXITCODE -ne 0) { throw "安装失败，请查看上面的 pip 错误" }

Write-Host "[4/4] 校验检索依赖并恢复公开论文库"
& $runtimePython -c "import scipy.stats; from sentence_transformers import SentenceTransformer, CrossEncoder"
if ($LASTEXITCODE -ne 0) { throw "检索依赖校验失败" }
& $runtimePython (Join-Path (Split-Path -Parent $projectRoot) "restore_corpus.py")
if ($LASTEXITCODE -ne 0) { throw "恢复论文库失败" }
Write-Host "安装成功。请双击 9_启动科研数据库检索.cmd，无需重新建库。"