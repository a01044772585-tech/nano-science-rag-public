@echo off
if "%~1"=="" (
  echo Select multiple PDF files and drag them together onto this CMD file.
  pause
  exit /b 1
)

set /a SUCCESS_COUNT=0
set /a FAILURE_COUNT=0

:PROCESS_NEXT
if "%~1"=="" goto FINISHED
echo.
echo ============================================================
echo Processing: %~nx1
echo ============================================================
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_stage1.ps1" -PdfPath "%~1"
if errorlevel 1 (
  echo Failed: %~nx1
  set /a FAILURE_COUNT+=1
) else (
  echo Completed: %~nx1
  set /a SUCCESS_COUNT+=1
)
shift
goto PROCESS_NEXT

:FINISHED
echo.
echo Batch finished. Success: %SUCCESS_COUNT%  Failed: %FAILURE_COUNT%
echo Results: %~dp0data\stage1
pause
