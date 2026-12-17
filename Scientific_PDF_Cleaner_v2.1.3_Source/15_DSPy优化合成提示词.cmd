@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "DSPY_CACHEDIR=%~dp0data\prompt_optimization\cache"
"%~dp0.dspy-env\Scripts\python.exe" "%~dp0scripts\collect_synthesis_feedback.py"
"%~dp0.dspy-env\Scripts\python.exe" "%~dp0scripts\build_synthesis_prompt_seedset.py"
"%~dp0.dspy-env\Scripts\python.exe" "%~dp0scripts\optimize_synthesis_prompt.py" --max-metric-calls 24 --auto-promote
if errorlevel 1 pause
