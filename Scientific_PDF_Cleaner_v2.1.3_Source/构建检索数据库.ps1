$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot
$taskPython = Join-Path $projectRoot ".retrieval-env\Scripts\python.exe"
$modelCache = Join-Path $projectRoot ".retrieval-models"
if (-not (Test-Path -LiteralPath $taskPython)) {
    throw "尚未安装检索环境。请先双击 7_安装检索环境.cmd"
}
New-Item -ItemType Directory -Force -Path $modelCache | Out-Null
$env:HF_HOME = $modelCache
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
& $taskPython -m chiral_rag build-index `
    --stage1-root "data\stage1" `
    --db "data\retrieval\scientific_rag.sqlite" `
    --model "BAAI/bge-base-en-v1.5" `
    --model-cache $modelCache `
    --batch-size 16 `
    --device cpu
if ($LASTEXITCODE -ne 0) { throw "数据库构建失败，退出码：$LASTEXITCODE" }
Write-Host "数据库构建完成。以后新增切片后重复运行即可增量更新。" -ForegroundColor Green

