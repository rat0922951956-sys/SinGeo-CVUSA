# SinGeo 在 CVUSA 上的复现与训练反馈课程

当查询图只保留 70° 的街景时，模型能否从 8,884 张俯视图中找出同一地点？本项目复现 [SinGeo](https://github.com/Yangchen-nudt/SinGeo) 的单模型主实验，并用训练中的检索反馈调整裁剪视场与旋转概率。两组共用 ConvNeXt-B、损失和推理流程。

**70° 查询的首位召回率从 56.61% 提高到 58.20%，平均多命中 141 次。** 180° 下则从 89.83% 降至 88.76%。是否适合采用反馈课程，取决于查询的视场分布。

## 先复核已有结果

使用 Python 3.10 或更高版本，在仓库根目录运行。下面两条命令仅依赖标准库，无需 GPU、图像或权重。

```bash
python summarize.py
python -m unittest -v test_prepare_cvusa test_summarize
```

脚本从 [线性课程](results/baseline/metrics.csv) 和 [反馈课程](results/adaptive/metrics.csv) 的 26 条记录复算 [20 项条件与指标组合](results/comparison.csv)，并检查 [52 个配对差值](results/paired.csv)。用 `python summarize.py --output recomputed` 可另存表格。

| 查询条件 | 原文 R@1 | 复现 R@1 | 反馈课程 R@1 | 变化（百分点） |
|:--|--:|--:|--:|--:|
| 正北对齐全景 | 97.3% | 96.53% | 96.62% | +0.09 |
| 随机朝向 360° | 96.8% | 96.19% | 95.74% | −0.45 |
| 随机朝向 180° | 91.8% | 89.83% | 88.76% | −1.08 |
| 随机朝向 90° | 70.1% | 69.62% | 70.48% | +0.85 |
| 随机朝向 70° | 58.0% | 56.61% | 58.20% | +1.59 |

原文数字来自 [SinGeo 表 1、表 2](https://arxiv.org/html/2603.09377v2)。变化列按未舍入的配对结果计算。每组只训练一次，种子为 42，均评估第 80 轮权重。随机朝向采用 41、42、43 三个取景种子，正北对齐只评一次。三次取景不能估计独立训练的方差。详见[实验结果与限制](RESULTS.md)。

## 从数据开始复现

1. 到 [MVRL 官方 CVUSA 页面](https://mvrl.cse.wustl.edu/datasets/cvusa/) 申请 Zhai 等人在 CVPR 2017 使用的子集。按[数据说明](DATASET.md)准备 35,532 对训练样本和 8,884 对验证样本。
2. 按[训练与评测指南](TRAINING.md)配置 GPU 环境、生成近邻缓存、训练两个模型，再用同一组取景种子评估。仓库不含原始影像、坐标、划分表和模型权重。
3. 运行下列命令汇总新结果，保留随仓库发布的原始统计。

```bash
python summarize.py --baseline runs/baseline/metrics.csv --adaptive runs/adaptive/metrics.csv --output runs/comparison
```

## 改动与证据

- [train.py](train.py) 将两次实验整理为 `baseline` 与 `adaptive` 两个模式。[共用模型与采样器](singeo/)保留原有负样本组合。
- [cvusa_curriculum.py](cvusa_curriculum.py) 以批内全景检索首位命中为反馈，按历史得分对整批分组。从第 5 轮起调整增强强度，同时抽取约 10% 的批次回放全景。
- [课程日志](results/adaptive/curriculum.csv)显示，第 40 轮三组的计划视场约为 180° 至 181°，线性计划为 215°。反馈趋于饱和，组间差异很小。本实验同时启用调度和回放，无法单独估计各自的贡献。
- [evaluate_cvusa_paired.py](evaluate_cvusa_paired.py) 对同一末轮模型评估五种查询条件。随附结果来自原始实验记录，整理后的入口尚未重新完成两次 80 轮训练。

## 来源

本仓库为独立复现与改进。上游工作为 Chen 等人的 [SinGeo: Unlock Single Model’s Potential for Robust Cross-View Geo-Localization](https://arxiv.org/abs/2603.09377)。保留[原项目 MIT 许可](LICENSE)。数据集的引用及获取条件见 [DATASET.md](DATASET.md)。
