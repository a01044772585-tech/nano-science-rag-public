@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0独立数据库管理.ps1"
if errorlevel 1 pause

