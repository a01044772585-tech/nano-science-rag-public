# 自动光谱提取验证

在两篇论文的三个已知图板中，自动处理能定位 20 条曲线的目标峰，但重叠位图会漏掉大量数据。峰位一致性和整条曲线恢复率需要分开看。

![三个论文图板上的峰位差异与受控位图测试](validation.png)

[可编辑矢量图](validation.svg) · [论文图板逐线数据](peaks.csv) · [模拟测试数据](controlled.csv) · [面板对齐结果](alignment.json)

## 论文原图

| 图板 | 自动提取 | 峰位平均绝对差 | 最大绝对差 |
|---|---|---:|---:|
| S25a · 位图 CD | 5 条，2,229 点 | 1.354 nm | 1.437 nm |
| S26a · 矢量 CD | 5 条，3,399 点 | 0.636 nm | 0.674 nm |
| S33 · 矢量 Raman | 10 条，7,628 点 | 1.389 cm⁻¹ | 1.390 cm⁻¹ |

- **a** 对 [Small 补充材料](https://doi.org/10.1002/smll.202301218) PDF 第 25 页的两个 CD 图板取每条线的最大纵值对应波长。颜色对应各图图例，不代表跨图相同样品。横坐标为自动值减人工设置参考值。
- **b** 对 S25a 统计每条线有有效纵值的横向列比例。自动框选宽 703 列，人工框选宽 708 列，均不插值。自动覆盖率为 34.0%–100%，均值 63.4%。橄榄色两点都为 100%，垂直错开展示。曲线被遮住或混入文字均可能改变结果。
- **c** 在 [JACS 补充材料](https://doi.org/10.1021/jacs.5c10355) PDF 第 40 页 S33 的 980–1,020 cm⁻¹ 区间取局部最高点。按图中从上至下的顺序编号。自动结果只保留带纵向偏移的相对高度，未验证绝对强度。
- **d** 使用数学函数生成五张位图，检验峰以外的曲线恢复能力。每条曲线先在自身的 801 个位置上计算命中率，再对该场景的全部参考曲线取均值。

自动流程仅接收 PDF 和页码，先完成定位、OCR 和提取，随后用框位置匹配图板、颜色匹配曲线。人工分支使用固定轴值、框和位图图例遮罩，与自动分支共享取点引擎。20 条峰位偏差均为负，提示共同的坐标标定偏差。上述差值衡量两个流程的一致性，无法推断相对于仪器原始数据的绝对精度。三张图均用于开发调试，共用刻度的曲线也不相互独立，未作推断统计。未估计全库召回率。

## 已知真值的压力测试

| 场景 | 参考条数 | 输出条数 | 峰位误差不超过 5 nm 的条数 | 参考点命中率 |
|---|---:|---:|---:|---:|
| 单曲线 | 1 | 1 | 1 | 99.0% |
| 三线重叠 | 3 | 2 | 1 | 33.0% |
| 六线重叠 | 6 | 4 | 3 | 31.8% |
| 六线低分辨率 | 6 | 8 | 3 | 31.1% |
| 同色实虚线 | 2 | 1 | 1 | 49.4% |

模拟曲线为正负高斯峰叠加，横轴 400–800 nm。普通场景先渲染为 1,000 × 700 像素，低分辨率先渲染为 400 × 280 再放大。输出按 RGB 欧氏距离最近且不超过 65 配对，每条输出只计一次。同色时先匹配第一条参考线。按参考横坐标线性重采样，相邻端点缺失时不跨缺口补点。纵值误差不超过 10 个模拟单位算命中，缺列、缺线及图外点均记为未命中。多检出的线不计入命中率，另列输出数。低分辨率场景多检出两条，说明仅靠输出数量不能判断提取质量。

首次运行五张图均未通过校准，发现负刻度减号被遗漏。当前版本在首次拟合失败时检查更宽区域中分离的减号，并放宽边框端点容差。此表为修正后同一批测试的回归结果，不能视为盲测。单色多线及强重叠仍需复核。

## 复现

在仓库根目录用 Python 3.12 和 PowerShell 运行。谱图环境与检索环境分离。只使用 RapidOCR 包自带的识别模型，通过 ONNX Runtime 加载，不调用它的完整检测管线。

~~~powershell
$app = "Scientific_PDF_Cleaner_v2.1.3_Source"
python -m venv "$app/.spectra-venv"
$spec = "$app/.spectra-venv/Scripts/python.exe"
& $spec -m pip install -r "$app/requirements-spectra.txt"
& $spec -m pip install --no-deps rapidocr-onnxruntime==1.4.4
& $spec "$app/tests/test_spectra_auto.py"
& $spec -m pip install matplotlib
& $spec docs/spectra/controlled.py generate "$env:TEMP/spectra-check.pdf"
& $spec docs/spectra/controlled.py score "$env:TEMP/spectra-check.pdf"
& $spec docs/spectra/figure.py
~~~

无原文也能运行模拟测试和使用现有 CSV 重绘。若具备两份补充材料，依次传入 Small、JACS 的本地 PDF 文件，运行以下命令重建峰位表。脚本会检查页码对应的框、曲线数与颜色。绘图脚本使用 183 mm 宽幅，输出 SVG、PDF、600 dpi PNG 及 TIFF。有可选的 Nature Figure 对齐审计模块时会同步生成对齐报告。

~~~powershell
& $spec docs/spectra/benchmark.py "small-si.pdf" "jacs-si.pdf"
& $spec docs/spectra/figure.py
~~~

启动源码版检索服务后访问 [/spectra](http://127.0.0.1:8765/spectra)。公开语料不含原 PDF，需导入本机原件。详见[工作台说明](../../Scientific_PDF_Cleaner_v2.1.3_Source/src/chiral_rag/spectra/README.md)。
