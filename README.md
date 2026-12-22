# 纳米科学 RAG · Nano Science RAG

## 从论文谱图到答案

[查看读图流程图](docs/spectra/workflow.png) · [矢量图](docs/spectra/workflow.svg) · [Windows 免安装版](https://github.com/a01044772585-tech/nano-science-rag-public/releases/tag/spectra-v3)

完整版和源码版支持自动识别、普通事实问答、配方复现和科研构思。相关曲线先按 DOI、页码、谱种和质量筛选，每问最多引用 3 组图。科研构思在提出假设前接收读数，仅入选方案引用的证据进入成文。轻量版用于检索和预览。

## 原始论文 PDF

**[按标题、DOI 查找正文与补充材料](papers/README.md)** · [GitHub 原件发布页](https://github.com/a01044772585-tech/nano-science-rag-public/releases/tag/papers-v1) · [下载配套工具](https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/papers-v1/PDF-Tools.zip)

118 份正文、104 份补充材料共 4,721 页，原文件合计约 1.64 GB。新版源码在检索结果和谱图页提供原文入口，首次打开时联网获取并校验该文档，之后从本机读取。下方 spectra-v3 免安装包未内嵌原件，如需离线使用请按[补装步骤](papers/README.md#如何使用)将 papers 文件夹放在 START.cmd 旁边并运行 Download-All.cmd。仅需查看论文时，直接点击索引中的正文或 SI 即可。

## 论文、图谱和光谱联合检索

输入 **Raman SERS**，可将 DOI 限定为 **10.1021/jacs.5c10355**。点击“只检索，不调用模型”。在相关谱图中打开 SI 第 40 页的十条曲线，可展开覆盖该页的论文切片并导出 CSV。无需原 PDF 或 API 密钥。也可以搜索“圆二色”或“CD 600 nm”。符合筛选条件的曲线读数可进入问答。读数为图中估读，不能代替仪器原始数据。

[联合检索与数据说明](Scientific_PDF_Cleaner_v2.1.3_Source/src/chiral_rag/spectra/README.md) · [提取测试与原始统计表](docs/spectra/README.md) · [验证图](docs/spectra/validation.svg)

## Windows 10 / 11 x64 免安装下载

**[下载完整版](https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/spectra-v3/NanoRAG-Spectra-Full-Win64.zip)** · **[下载轻量版](https://github.com/a01044772585-tech/nano-science-rag-public/releases/download/spectra-v3/NanoRAG-Spectra-Lite-Win64.zip)**

1. 任选一个 ZIP，右键选择 **全部解压**，建议放在较短的可写路径，如 D:\NanoRAG。请预留 3 GB 空间。
2. 打开解压后的文件夹，双击 **START.cmd**。无需安装 Python 或单独下载模型。第一次启动要校验、展开文件并恢复数据库，请等待浏览器自动打开。
3. 保留启动窗口，输入 gold nanorods，点击 **只检索，不调用模型**。关闭服务请在启动窗口按 Ctrl+C。

| 版本 | 功能 | 浏览器未打开时，启动后点击 |
| --- | --- | --- |
| 完整版 | 论文、图谱、谱图库、位图和矢量曲线自动提取、混合检索、重排与可选问答 | [打开完整版](http://127.0.0.1:18765/retrieval) |
| 轻量版 | 相同三个数据库、BM25 检索、谱图复绘与 CSV 导出 | [打开轻量版](http://127.0.0.1:19765/retrieval) |

在完整版中可将自备 PDF 放到 Scientific_PDF_Cleaner_v2.1.3_Source/data/spectrum-pdfs，刷新光谱工作台后扫描。新增全文切片仍需源码版的导入环境。请解压到全新文件夹，避免旧数据库和端口占用。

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
| 扫描 PDF 和页数 | 222 份，4,721 页 |
| 产出候选的 PDF | 129 份 |
| 光谱记录 | 1,248 组（1,245 自动，3 人工设置对照） |
| 曲线与非空点 | 4,328 条，2,004,131 点 |
| 跨页范围匹配 | 977 组谱图与 2,196 个谱图–切片关联 |

位图 1,107 组，矢量 141 组。统计单位是提取记录，同一图板可能含两套标定。LinePilot 核心取点与 DataExtracker 在 1,396,480 个共同有值列中有 1,147,094 列相差不超过 3 像素（82.1%），未纳入任一侧缺失的列。程序一致性无法证明实验数据准确。剩余 271 组未匹配到包含该页的切片，仅显示文献和页码。位图重叠和坐标误读仍需人工核验。

公开数据包含论文原文切片和图谱证据。源码与语料分卷未附原 PDF、个人日志、密钥、模型权重或历史评测报告。完整版免安装包另含检索模型和 OCR 运行依赖。原始 PDF 在 papers-v1 中独立发布。使用论文内容时请引用对应 DOI，遵守原文许可。

## 从源码安装（开发者或需要新增 PDF）

1. 解压完整 ZIP 到较短的目录，例如 D:\NanoRAG。保留目录结构。推荐 Windows x64、Python 3.12 和 Edge 或 Chrome。
2. 打开 Scientific_PDF_Cleaner_v2.1.3_Source，首次运行 7_安装检索环境.cmd，等待安装成功。安装依赖和首次获取模型需要联网。
3. 运行 9_启动科研数据库检索.cmd，等待浏览器打开 [检索页面](http://127.0.0.1:8765/retrieval)。内含已建好的库，**无需重新建库**。请避免同时运行其他占用 8765 或 8880 端口的版本。
4. 在 [数据库页](http://127.0.0.1:8765/database) 查看数量。输入 gold nanorods circular dichroism，点击“只检索，不调用模型”。模型还没下载好时可先选择“仅 BM25”。[图谱](http://127.0.0.1:8880/index.html) 的实体视图首次启动需等待生成。
5. 生成答案需自行配置模型服务，启用后相关问题与证据可能发送给外部服务。只检索无需 API 密钥。新增 PDF 还需安装基础环境和 MinerU。

## 数据恢复与校验

corpus/ 中的分卷随项目下载，无需 Git LFS。安装和启动脚本会调用根目录的 restore_corpus.py。也可在根目录单独运行 python restore_corpus.py，仅需 Python 标准库。脚本校验每一卷及完整文件的 SHA-256，再执行 SQLite 完整性检查。

- 谱图库位于 Scientific_PDF_Cleaner_v2.1.3_Source/data/retrieval/spectra.sqlite
- 检索库位于 Scientific_PDF_Cleaner_v2.1.3_Source/data/retrieval/scientific_rag.sqlite
- 图谱库位于 纳米文献知识图谱/data/current_candidate.sqlite

脚本不覆盖已有数据库。从旧版升级或曾经启动过空库时，请解压到全新目录，以免继续使用旧库。仅在本机运行服务，不要提交本地配置、问答历史或私有数据。


[版本记录与下载校验值](CHANGELOG.md) · [开发、测试与回退指南](CONTRIBUTING.md)
