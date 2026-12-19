# 版本记录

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
