@echo off
chcp 65001 >nul
title PDF one-click to retrieval
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0一键PDF到检索.ps1"
if errorlevel 1 pause

