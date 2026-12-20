@echo off
cd /d "%~dp0"
if exist "..\runtime\python.exe" (
  "..\runtime\python.exe" -X utf8 -B download.py --all
) else (
  python -X utf8 -B download.py --all
)
if errorlevel 1 echo Download incomplete. Run again to retry.
pause
