@echo off
chcp 65001 >nul
cd /d "%~dp0"
".retrieval-env\Scripts\python.exe" "scripts\import_expert_feedback.py"
if errorlevel 1 (
  echo 专家表格存在缺项或标签矛盾，请按错误提示修改。
  pause
  exit /b 1
)
echo 已生成 data\expert_review\expert_gold.jsonl
pause
