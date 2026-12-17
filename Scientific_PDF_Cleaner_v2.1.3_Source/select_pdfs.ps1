$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = "Select one or more scientific PDF files"
$dialog.Filter = "PDF files (*.pdf)|*.pdf"
$dialog.Multiselect = $true
$dialog.CheckFileExists = $true
$dialog.RestoreDirectory = $true

if ($dialog.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) {
    Write-Host "No PDF selected."
    exit 0
}

$successCount = 0
$failureCount = 0
$errorLog = Join-Path $projectRoot "data\stage1\batch_errors.log"
foreach ($pdf in $dialog.FileNames) {
    Write-Host ""
    Write-Host "============================================================"
    Write-Host ("Processing: " + [System.IO.Path]::GetFileName($pdf))
    Write-Host "============================================================"
    try {
        & (Join-Path $projectRoot "run_stage1.ps1") -PdfPath $pdf
        $successCount += 1
    } catch {
        $failureCount += 1
        $message = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss') + " | " + $pdf + " | " + $_.Exception.Message
        Add-Content -LiteralPath $errorLog -Value $message -Encoding UTF8
        Write-Host ("This paper failed; continuing with the next one: " + $_.Exception.Message) -ForegroundColor Red
    }
}

$resultRoot = Join-Path $projectRoot "data\stage1"
Write-Host ""
Write-Host "============================================================"
Write-Host "Batch finished."
Write-Host ("Success: " + $successCount + "  Failed: " + $failureCount)
Write-Host ("Results: " + $resultRoot)
if ($failureCount -gt 0) { Write-Host ("Failure log: " + $errorLog) }
Write-Host "============================================================"

Start-Process explorer.exe -ArgumentList ('"' + $resultRoot + '"')
