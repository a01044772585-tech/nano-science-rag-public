# 纳米科学 RAG 维护指南

main 保存已验证的源码。每项改动从最新 main 创建独立分支，例如 fix/database-startup 或 feat/search-filters。提交时写清用途。合并前检查差异和测试结果。多人协作时通过拉取请求评审。

## 首次准备

在仓库根目录使用 PowerShell 和 Python 3.12。提交检查仅对启用它的克隆生效，扫描暂存文件名和常见密钥、路径格式，不能代替人工检查。

~~~powershell
git config --local core.hooksPath .githooks
git config --local pull.ff only
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
~~~

## 开发与验证

~~~powershell
git status -sb
git switch main
git pull --ff-only
git switch -c fix/database-startup
# 修改后
.\.venv\Scripts\python.exe -B check_project.py --corpus
git add -p
git diff --cached --stat
git diff --cached --check
git commit -m "修复数据库首次启动时的并发读取"
~~~

新文件需单独 git add。测试在临时目录运行，--corpus 会将公开分卷还原到临时库，检查校验值、SQLite 完整性、索引数量和查询日志。修改网页时还应在浏览器实测数据库明细、刷新、检索和图谱。检查 /api/health 的 source_root，防止连到其他副本。

## 数据和发布

- 只维护可公开的源码与 corpus/ 分卷。禁止加入个人密钥、原始 PDF、本机路径、工作数据库和查询日志。更新分卷前确认内容可再分发，单独审查脱敏和公开范围。
- 发布前更新 CHANGELOG.md，用新的标签标记已验证提交。不要移动旧标签。便携包作为 Release 附件单独发布，源码 ZIP 不含运行环境。
- 建议保留打包脚本、依赖清单及 SHA-256。发布后匿名下载到空目录，核对哈希并使用包内 Python 启动。验证两个版本均可检索及打开图谱。

## 排查与恢复

~~~powershell
git log --oneline --decorate -12
git show portable-v1 --stat
git diff portable-v1..main --stat
~~~

仅需查看旧文件时使用 git show 标签名:相对路径。需要撤销已发布改动时，在干净分支用 git revert 提交号，再运行检查。Git 只管理已提交内容，不会恢复本机问答历史、密钥或工作数据库。
