@echo off
if "%~1"=="" (
  echo Drag one PDF file onto this CMD file.
  pause
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_stage1.ps1" -PdfPath "%~1"
pause
