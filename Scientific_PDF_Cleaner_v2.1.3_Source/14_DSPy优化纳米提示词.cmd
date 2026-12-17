@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "DSPY_CACHEDIR=%~dp0data\prompt_optimization\cache"
"%~dp0.dspy-env\Scripts\python.exe" "%~dp0scripts\optimize_nano_prompt.py" --max-metric-calls 24
if errorlevel 1 pause
