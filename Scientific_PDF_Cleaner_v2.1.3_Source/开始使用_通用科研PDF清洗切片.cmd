@echo off
setlocal
title Scientific PDF Cleaner v2.2.0
set "APP=%~dp0启动科研PDF清洗程序_v2.2.0.exe"
if not exist "%APP%" (
  echo Application launcher is missing.
  pause
  exit /b 1
)
start "" "%APP%"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo The launcher failed with exit code %EXIT_CODE%.
  pause
)
exit /b %EXIT_CODE%
