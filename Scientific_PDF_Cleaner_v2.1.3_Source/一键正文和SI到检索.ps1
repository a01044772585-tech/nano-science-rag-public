param(
    [string]$MainPdf,
    [string[]]$SiPdf,
    [string]$Doi,
    [switch]$Force,
    [switch]$SkipOpen
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot

function Select-Pdf([string]$Title, [bool]$MultiSelect) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = $Title
    $dialog.Filter = "PDF 文件 (*.pdf)|*.pdf"
    $dialog.Multiselect = $MultiSelect
    $dialog.CheckFileExists = $true
    if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { return @() }
    return @($dialog.FileNames)
}

function Find-StageSummary([string]$SourcePdf) {
    $resolved = (Resolve-Path -LiteralPath $SourcePdf).Path
    foreach ($summaryPath in Get-ChildItem (Join-Path $projectRoot 'data\stage1') -Recurse -File -Filter '00_summary.json') {
        try {
            $summary = Get-Content -LiteralPath $summaryPath.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($summary.source_pdf -and ([IO.Path]::GetFullPath([string]$summary.source_pdf) -eq $resolved)) {
                return [PSCustomObject]@{ Summary = $summary; Folder = $summaryPath.Directory.FullName }
            }
        } catch {}
    }
    throw "没有找到正文处理结果：$resolved"
}

if (-not $MainPdf) {
    $selected = Select-Pdf '选择 DOI 对应的正文 PDF' $false
    if ($selected.Count -eq 0) { Write-Host '未选择正文，已取消。'; exit 0 }
    $MainPdf = $selected[0]
}
if (-not $SiPdf -or $SiPdf.Count -eq 0) {
    $SiPdf = Select-Pdf '选择同一 DOI 的 SI PDF（可多选；没有 SI 可取消）' $true
}

$mainArgs = @{ PdfPath = $MainPdf; DocumentRole = 'main' }
if ($Doi) { $mainArgs.Doi = $Doi }
if ($Force) { $mainArgs.Force = $true }
& (Join-Path $projectRoot 'run_stage1.ps1') @mainArgs

$mainResult = Find-StageSummary $MainPdf
$mainSummary = $mainResult.Summary
$resolvedDoi = if ($Doi) { $Doi } else { [string]$mainSummary.doi }
if (-not $resolvedDoi) {
    throw '正文中没有可靠识别到 DOI。请使用 -Doi 10.xxxx/xxxxx 重新运行。'
}
$contextTitle = [string]$(if ($mainSummary.context_title) { $mainSummary.context_title } else { $mainSummary.title })
$signaturePath = Join-Path $mainResult.Folder '03_abstract_signatures.json'
$contextGuidance = ''
if (Test-Path -LiteralPath $signaturePath) {
    $signature = Get-Content -LiteralPath $signaturePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $contextGuidance = [string]$signature.abstract
}

foreach ($supplement in @($SiPdf)) {
    if (-not $supplement) { continue }
    $siArgs = @{
        PdfPath = $supplement
        Doi = $resolvedDoi
        DocumentRole = 'supplementary'
        ContextTitle = $contextTitle
        ContextGuidance = $contextGuidance
    }
    if ($Force) { $siArgs.Force = $true }
    & (Join-Path $projectRoot 'run_stage1.ps1') @siArgs
}

& (Join-Path $projectRoot '构建检索数据库.ps1')
$taskPython = Join-Path $projectRoot '.retrieval-env\Scripts\python.exe'
& $taskPython -m chiral_rag export-contexts `
    --db (Join-Path $projectRoot 'data\retrieval\scientific_rag.sqlite') `
    --output (Join-Path $projectRoot 'data\doi_contexts')
if ($LASTEXITCODE -ne 0) { throw 'DOI 上下文 JSON 导出失败。' }

Write-Host "正文与 SI 已绑定到 DOI 上下文：$resolvedDoi" -ForegroundColor Green
if (-not $SkipOpen) {
    & (Join-Path $projectRoot '启动检索网页服务.ps1') -View retrieval
}
