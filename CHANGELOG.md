# 版本记录

## papers-v1

- 发布 222 份原始 PDF、DOI 索引、校验值和独立下载工具。保留 spectra-v2 为默认软件发布页。
- 新版源码从本地或 GitHub 原件缓存打开检索切片与谱图对应 PDF 页。文件按文档 ID 匹配，不按题名猜测。

## spectra-v2

- 合并 PDF 矢量折线、位图取色、OCR 标定及 LinePilot 双引擎检查。新建谱图库并接入检索页、问答关联展示和光谱工作台。
- 完整版支持本地 PDF 谱图提取。两个免安装包均带三套数据库，支持无 PDF 复绘和 CSV 导出。
- 发布文件的 SHA-256 见 [GitHub Release](https://github.com/a01044772585-tech/nano-science-rag-public/releases/tag/spectra-v2)。请使用独立目录，不覆盖旧库。


## 待发布

- 增加隔离测试、公开语料还原检查、可选的本地提交检查、故障反馈与拉取请求模板。

## portable-v1

[Windows 免安装版](https://github.com/a01044772585-tech/nano-science-rag-public/releases/tag/portable-v1) · 源码基线 0956b30

- Full 提供关键词、向量、混合检索与重排，Lite 提供关键词检索。两版均可浏览图谱。
- 公开快照包含 222 份正文及 SI、9,466 个切片、7,239 个图谱节点及 12,811 条证据链接。
- 首次启动先初始化 SQLite，解决并发读取时的锁定问题。

| Windows x64 文件 | SHA-256 |
| --- | --- |
| NanoRAG-Full-Win64.zip | 261ee666d16970e840346851bb7ed8e0b20df750740ce126f0cc205b5e4fe426 |
| NanoRAG-Lite-Win64.zip | 5db96f38f032be593c6a7bd11c8f4fd5d6b1725577d199bcc750f21a410bef5b |
