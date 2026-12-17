@echo off
chcp 65001 >nul
title 通用科研PDF清洗与切片程序自检
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0程序自检.ps1"
pause
