# CVUSA 主实验复现

本目录把两次实际使用的训练入口合并为 `train.py`。线性课程与训练反馈课程共用数据划分、ConvNeXt-B、六项对比损失、优化器和推理代码。只核验已发布的数值时，在仓库根目录执行 `python summarize.py` 即可，无需安装训练依赖或准备图像。

## 1. 环境与数据

建议在 Linux、Python 3.10 或 3.11、单张 CUDA GPU 下运行。先在独立环境中安装与本机 CUDA 驱动匹配的 PyTorch 和 torchvision，再安装其他依赖。`requirements.txt` 给出兼容范围，不代表原实验环境的逐包快照。所有命令均从仓库根目录执行。

```bash
python -m pip install -r requirements.txt
python -c "import torch, timm, albumentations, transformers; print(torch.__version__, torch.cuda.is_available())"
python -m unittest -v test_training
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
DATA=data/CVUSA
python prepare_cvusa.py "$DATA" --check-gps
python calc_distance_cvusa.py --data "$DATA" --output runs/gps.npz
```

单元测试使用合成张量和小型模型检查近邻排序、反馈课程、六项损失更新和检索指标。训练入口和配对评估入口的测试模拟图像加载与 GPU 计算，检查配置分支、取景种子顺序和 `--verify` 的一致与不一致两条路径。缺少必要依赖时会跳过相应测试。完整数据上的训练和评估需另行运行。

将 `DATA` 设为包含 `splits/` 和 `split_locations/` 的目录。图像与划分文件按 [数据说明](DATASET.md) 单独获取。默认的 GPS 脚本每次处理 512 行，可用 `--chunk 128` 降低内存占用。只需生成一次近邻缓存，两个模型使用同一份。

**近邻口径**　沿用上游 `calc_distance_cvusa.py` 的行为，按训练 ID 在 `all.csv` 中取第 3、4 列，把原始经纬度数值直接传给 scikit-learn 的 haversine 函数。该函数按弧度解释参数，原始数值若为度，排序会与先转弧度得到的地理近邻有差异。此处用于复现实验采样，不应将其用于估计实际地表距离。发布版改用分块计算、显式排除自身、以 NumPy 数组保存每个训练 ID 的 128 个近邻。未逐项核对原训练机近邻缓存，不保证排序完全一致。

**初始化权重**　使用 timm 的 `convnext_base.fb_in22k_ft_in1k_384`。环境变量 `SIN_GEO_CONVNEXT` 可指向本地对应的预训练权重文件，例如 `export SIN_GEO_CONVNEXT=weights/convnext_base.fb_in22k_ft_in1k_384.safetensors`。未指定时 timm 使用本地缓存或尝试联网下载。两组需使用同一份预训练权重。仓库不附带预训练和已训练模型。

## 2. 两组训练

```bash
python -u train.py baseline --data "$DATA" --gps runs/gps.npz --output runs/baseline
python -u train.py adaptive --data "$DATA" --gps runs/gps.npz --output runs/adaptive
```

每组写入新的输出目录。脚本拒绝覆盖已有运行，重跑时指定不同的 `--output`。每轮写入 `train.csv`，包含损失、学习率和定期验证的 180° R@1。自适应组另写 `curriculum.csv`，记录按回放前得分计算的组进度所对应的视场、卫星图保持原朝向的概率以及回放分配后的批次数。训练结束时保存 `weights_end.pth`。训练期 180° 验证得分最高的模型另存为 `weights_best.pth`，后续主实验只用末轮权重。

| 参数 | 主实验取值 |
| --- | --- |
| 训练与评估划分 | 35,532 对训练图像，8,884 对验证图像 |
| 训练随机种子、轮数、批大小 | 42、80、16，默认使用 4 个加载进程 |
| 卫星图、全景图输入 | 384 × 384、140 × 768，均为高 × 宽 |
| 优化器与调度 | AdamW，初始学习率 0.0001，预热 1 轮，余弦衰减 |
| 显存与数值计算 | 梯度检查点、CUDA 混合精度、按值裁剪至 ±100 |
| 采样与验证 | 首轮用 GPS 近邻，每 4 轮进行 180° 验证并更新特征近邻 |

训练中的相似度计算保留上游完整矩阵方案，35,532 × 35,532 个 FP32 元素约占 4.7 GiB，拼接时还需额外的主机内存。数据加载器和模型也需要独立内存。可用 `--batch-size`、`--workers`、`--epochs` 与 `--seed` 调试，改动它们会影响可比性。单轮调试不覆盖第五轮才开始的自适应逻辑。

## 3. 两种课程的区别

每个训练样本生成两幅地面图和两幅卫星图，四路图像共享编码器。`singeo/trainer.py` 对六个图像对计算对称 InfoNCE，标签平滑系数为 0.1。原始地面与卫星图的权重为 1，两项同视角损失各为 0.5，其余三项跨视角损失各为 0.25。

设第 $t$ 轮的线性进度为 $u=t/80$。原版统一取 $p=u$，第二幅地面图的视场为 $360-290p$ 度，第二幅卫星图以 $0.75p$ 的概率旋转 90°，两个方向等概率。

自适应版在 `cvusa_curriculum.py` 中维护历史命中得分。每次样本进入训练时，用原始地面特征在批内检索原始卫星特征，正确匹配并列第一也记为命中。得分初值为 0.5，旧得分占 0.8，本次命中指示值占 0.2。反馈脱离梯度计算。每轮保留原采样器的完整批次，按批次平均得分排序后近似三等分。

前四轮采用线性课程。从第五轮起，以第 $g$ 组回放前的平均得分 $c_g$ 修正进度，并避免同组进度回退。

$$
h_g=\operatorname{clip}((c_g-0.7)/0.3,-1,1),\quad
p_{g,t}=\max\{p_{g,t-1},\operatorname{clip}(u+0.12\cdot4u(1-u)h_g,0,1)\}.
$$

随后随机抽取约 10% 的批次回放随机朝向全景，这些批次的卫星图旋转沿用线性计划。用于更新难负样本的训练集查询图也沿用线性视场。两种方法的推理阶段都只需单路编码、归一化及相似度排序。

## 4. 配对评估与汇总

```bash
python evaluate_cvusa_paired.py runs/baseline/weights_end.pth runs/baseline/metrics.csv --data "$DATA" --verify
python evaluate_cvusa_paired.py runs/adaptive/weights_end.pth runs/adaptive/metrics.csv --data "$DATA" --verify
python summarize.py --baseline runs/baseline/metrics.csv --adaptive runs/adaptive/metrics.csv --output runs/comparison
```

评估批大小为 16，加载进程为 4，固定配对顺序。条件 0 表示正北对齐，只评估一次。360°、180°、90°、70° 分别重置数据加载器生成器，使用种子 41、42、43，每个模型共输出 13 行。两个方法使用一致的加载顺序和随机设置，以便做朝向配对比较。评估种子之间的波动不能表示多次独立训练的波动。

检索排名按严格高于正确匹配的候选数加一计算。R@1% 取前 88 名。`--verify` 额外将正北对齐的 R@1 与上游评分函数交叉核对。输出文件必须是新的 CSV 文件，计算中的记录保存在同名 `.partial.csv` 文件中，完成所有条件后才改名。

## 来源与复现边界

训练、模型、变换、采样及评分模块改编自 [Yangchen-nudt/SinGeo](https://github.com/Yangchen-nudt/SinGeo)，保留原作者 [MIT 许可](LICENSE)。原论文为 Chen 等人的 [SinGeo](https://arxiv.org/abs/2603.09377)，CVPR 2026。上游还引用 Sample4Geo 和 ConGeo。新增部分包括训练反馈课程和配对评估。第三方数据与权重依各自使用条件获取。

发布版仅保留 CVUSA 单 GPU 主实验所需路径，合并了两个训练入口，移除服务器专用目录，并以固定文件名保存最佳和最终权重。GPU 算子、依赖版本、初始权重、近邻次序与加载器随机序列均可能影响结果。仓库中的原始评估汇总来自已有训练记录，不能将其视为重新运行发布版代码得到的独立验证。
