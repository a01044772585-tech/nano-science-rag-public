param([Parameter(Mandatory=$true)][string]$PdfPath)
& (Join-Path $PSScriptRoot "run_stage1.ps1") -PdfPath $PdfPath
exit $LASTEXITCODE
