param(
    [string[]]$PdfPath,
    [switch]$Force,
    [switch]$SkipOpen
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

if (-not (Test-Path -LiteralPath (Join-Path $projectRoot ".retrieval-env\Scripts\python.exe"))) {
    throw "尚未安装检索环境。请先双击 7_安装检索环境.cmd"
}
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot ".mineru-venv\Scripts\python.exe"))) {
    throw "尚未安装 MinerU。请先双击 3_安装MinerU.cmd"
}

if (-not $PdfPath -or $PdfPath.Count -eq 0) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = "选择要清洗、切片并加入检索数据库的 PDF"
    $dialog.Filter = "PDF 文件 (*.pdf)|*.pdf"
    $dialog.Multiselect = $true
    $dialog.CheckFileExists = $true
    $dialog.RestoreDirectory = $true
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
        Write-Host "未选择 PDF，流程已取消。"
        exit 0
    }
    $PdfPath = @($dialog.FileNames)
}

# A standalone SI import cannot guarantee DOI-level linkage. Route a single
# obvious SI file into the paired workflow and ask for its main article.
$siPatterns = '(?i)(?:^SI[_ -]|[_-]si[_-]|supporting|supplement|suppmat|moesm|\.sapp(?:\.|$)|[_-]sm(?:\.|$)|[_-]esm(?:\.|$)|-sup-)'
$siCandidates = @($PdfPath | Where-Object { [IO.Path]::GetFileName($_) -match $siPatterns })
$backgroundSiImport = $false
if ($siCandidates.Count -gt 0) {
    if ($PdfPath.Count -ne 1) {
        throw "检测到 SI。多篇独立 PDF 无法可靠判断 DOI 配对，请使用 12_正文和SI共同入库.cmd 按 DOI 分组处理。"
    }
    if ($SkipOpen) {
        # Web imports have no visible desktop. Avoid an invisible modal picker
        # and import the SI as supplementary; DOI/title matching can link it.
        $backgroundSiImport = $true
    } else {
    Add-Type -AssemblyName System.Windows.Forms
    $mainDialog = New-Object System.Windows.Forms.OpenFileDialog
    $mainDialog.Title = "检测到 SI：请选择它对应的正文 PDF"
    $mainDialog.Filter = "PDF 文件 (*.pdf)|*.pdf"
    $mainDialog.Multiselect = $false
    $mainDialog.CheckFileExists = $true
    if ($mainDialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
        throw "SI 必须与对应正文共同入库；未选择正文，因此没有修改数据库。"
    }
    $bundleArgs = @{ MainPdf = $mainDialog.FileName; SiPdf = @($PdfPath[0]); SkipOpen = $SkipOpen }
    if ($Force) { $bundleArgs.Force = $true }
    & (Join-Path $projectRoot "一键正文和SI到检索.ps1") @bundleArgs
    exit $LASTEXITCODE
    }
}

$successCount = 0
$failureCount = 0
$failures = @()
Write-Host ""
Write-Host "PDF → MinerU → 清洗 → 摘要弱指导单层切片 → 增量数据库 → 检索" -ForegroundColor Cyan
Write-Host "共选择 $($PdfPath.Count) 篇 PDF。"

foreach ($pdf in $PdfPath) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host ("处理：" + [System.IO.Path]::GetFileName($pdf)) -ForegroundColor Cyan
    Write-Host "============================================================"
    try {
        $arguments = @{ PdfPath = $pdf }
        if ($backgroundSiImport) { $arguments.DocumentRole = 'supplementary' }
        if ($Force) { $arguments.Force = $true }
        & (Join-Path $projectRoot "run_stage1.ps1") @arguments
        $successCount += 1
    } catch {
        $failureCount += 1
        $failures += "$pdf | $($_.Exception.Message)"
        Write-Host ("该论文处理失败，继续下一篇：" + $_.Exception.Message) -ForegroundColor Red
    }
}

if ($successCount -eq 0) {
    throw "没有任何 PDF 成功完成切片，因此未修改数据库。"
}

Write-Host ""
Write-Host "正在把全部有效 06_chunks.json 增量写入独立数据库…" -ForegroundColor Cyan
& (Join-Path $projectRoot "构建检索数据库.ps1")

Write-Host ""
Write-Host "一键流程完成：成功 $successCount 篇，失败 $failureCount 篇。" -ForegroundColor Green
if ($failures.Count -gt 0) {
    Write-Host "失败项目：" -ForegroundColor Yellow
    $failures | ForEach-Object { Write-Host $_ -ForegroundColor Yellow }
}

if (-not $SkipOpen) {
    & (Join-Path $projectRoot "启动检索网页服务.ps1") -View retrieval
}
