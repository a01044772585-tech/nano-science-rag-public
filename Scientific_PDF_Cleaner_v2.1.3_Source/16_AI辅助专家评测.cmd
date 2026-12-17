@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".retrieval-env\Scripts\python.exe" (
  echo 未找到检索环境，请先运行 7_安装检索环境.cmd
  pause
  exit /b 1
)
".retrieval-env\Scripts\python.exe" "scripts\prepare_ai_expert_review.py" --target 200 --runs 3 --workers 4
echo.
echo 输出目录：data\expert_review
pause
