# 纳米科学 RAG · Nano Science RAG

## 源码版新增全自动光谱提取

[查看测试报告、逐线数据和安装步骤](docs/spectra/README.md) · [矢量图](docs/spectra/validation.svg)

自动定位论文谱图、读取刻度、提取 PDF 折线或按颜色取点。支持整篇扫描、全库增量扫描、叠图检查及 CSV 导出。公开语料不含原 PDF。下方 portable-v1 免安装包早于本次更新，要使用光谱功能请按报告安装源码版。

![论文光谱峰位及模拟多线测试](docs/spectra/validation.png)

## Windows 10 / 11 x64 免安装下载

**[下载完整版 · 625 MB](https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/portable-v1/NanoRAG-Full-Win64.zip)** · **[下载轻量版 · 89 MB](https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/portable-v1/NanoRAG-Lite-Win64.zip)**

1. 任选一个 ZIP，右键选择 **全部解压**，建议放在较短的可写路径，如 D:\NanoRAG。请预留 3 GB 空间。
2. 打开解压后的文件夹，双击 **START.cmd**。无需安装 Python 或单独下载模型。第一次启动要校验、展开文件并恢复数据库，请等待浏览器自动打开。
3. 保留启动窗口，输入 gold nanorods，点击 **只检索，不调用模型**。关闭服务请在启动窗口按 Ctrl+C。

| 版本 | 功能 | 浏览器未打开时，启动后点击 |
| --- | --- | --- |
| 完整版 | 论文库、图谱、关键词与向量混合检索、重排、可选生成问答 | [打开完整版](http://127.0.0.1:18765/retrieval) |
| 轻量版 | 相同论文库与图谱、BM25 关键词检索 | [打开轻量版](http://127.0.0.1:19765/retrieval) |

本地检索无需 API 密钥。生成问答需个人密钥，会把相关问题和证据发送到模型服务。便携版不包含 MinerU 导入环境或原始 PDF。两个版本使用单独的本地数据目录。请保留解压后的完整文件夹。

如果你拿到的是 nano-science-rag-public-main.zip，这是 GitHub 自动生成的源码包。普通用户请点击上方的免安装下载链接。

[下载源码和论文数据（ZIP）](https://github.com/a01044772585-tech/nano-science-rag-public/archive/refs/heads/main.zip)

本地科研文献检索与问答工具，支持正文和补充材料（SI）关联、BM25 与向量混合检索、交叉编码器重排、知识图谱与证据浏览。GitHub 托管源码及数据，网页服务在你的电脑上运行。

## 随附数据

| 数据 | 数量 |
| --- | ---: |
| DOI 文献组 | 118 |
| 正文及 SI | 222（含 104 份 SI） |
| 论文文本切片、全文索引、768 维向量 | 各 9,466 |
| 图谱节点 | 7,239 |
| 关系事件 | 10,504 |
| 证据链接 | 12,811 |

公开数据包含论文原文切片和图谱证据。未附原 PDF、个人日志、密钥、模型权重或历史评测报告。原 PDF 跳转需另备文件。使用论文内容时请引用对应 DOI，遵守原文许可。

## 从源码安装（开发者或需要新增 PDF）

1. 解压完整 ZIP 到较短的目录，例如 D:\NanoRAG。保留目录结构。推荐 Windows x64、Python 3.12 和 Edge 或 Chrome。
2. 打开 Scientific_PDF_Cleaner_v2.1.3_Source，首次运行 7_安装检索环境.cmd，等待安装成功。安装依赖和首次获取模型需要联网。
3. 运行 9_启动科研数据库检索.cmd，等待浏览器打开 [检索页面](http://127.0.0.1:8765/retrieval)。内含已建好的库，**无需重新建库**。请避免同时运行其他占用 8765 或 8880 端口的版本。
4. 在 [数据库页](http://127.0.0.1:8765/database) 查看数量。输入 gold nanorods circular dichroism，点击“只检索，不调用模型”。模型还没下载好时可先选择“仅 BM25”。[图谱](http://127.0.0.1:8880/index.html) 的实体视图首次启动需等待生成。
5. 生成答案需自行配置模型服务，启用后相关问题与证据可能发送给外部服务。只检索无需 API 密钥。新增 PDF 还需安装基础环境和 MinerU。

## 数据恢复与校验

corpus/ 中的分卷随项目下载，无需 Git LFS。安装和启动脚本会调用根目录的 restore_corpus.py。也可在根目录单独运行 python restore_corpus.py，仅需 Python 标准库。脚本校验每一卷及完整文件的 SHA-256，再执行 SQLite 完整性检查。

- 检索库位于 Scientific_PDF_Cleaner_v2.1.3_Source/data/retrieval/scientific_rag.sqlite
- 图谱库位于 纳米文献知识图谱/data/current_candidate.sqlite

脚本不覆盖已有数据库。从旧版升级或曾经启动过空库时，请解压到全新目录，以免继续使用旧库。仅在本机运行服务，不要提交本地配置、问答历史或私有数据。


[版本记录与下载校验值](CHANGELOG.md) · [开发、测试与回退指南](CONTRIBUTING.md)
