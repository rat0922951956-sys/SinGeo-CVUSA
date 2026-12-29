# CVUSA 数据获取与校验

## 申请标准子集

在 [MVRL 的 CVUSA 官方页面](https://mvrl.cse.wustl.edu/datasets/cvusa/) 的 **Dataset Download** 下选择 **submit a request**。获得访问权限后，选用 Zhai 等人在 CVPR 2017 使用的子集，保留解压后的目录和划分文件。完整的百万级数据与本实验的 44,416 对图像规模不同。

官方页面要求申请访问，未说明可公开再分发原始数据。本仓库提供获取指引、校验工具和实验汇总。图像、坐标、配对表和近邻缓存均保留在使用者本地，请按获取数据时的条款使用。代码的许可证仅适用于相应代码。

## 目录与配对规则

将直接包含 `splits/` 的目录作为数据根目录。以下为常见的目录布局，具体图像路径由 CSV 的前两列决定。

```text
CVPR_subset/
├── bingmap/19/              卫星参考图
├── streetview/panos/        地面全景查询图
├── splits/
│   ├── train-19zl.csv       35,532 对训练样本
│   └── val-19zl.csv          8,884 对评估样本
└── split_locations/
    └── all.csv              从坐标构建训练近邻时使用
```

[SinGeo 数据加载器](https://github.com/Yangchen-nudt/SinGeo/blob/main/singeo/dataset/cvusa.py) 按行读取无表头的 CSV，前两列依次是卫星图和全景图的相对路径，第三列为可选标注路径。卫星文件名去掉扩展名后应为数字，用作检索配对 ID。上游评估代码中的 `test` 对应 `val-19zl.csv`。比较各视场角时应保持相同的评估样本和行序。

## 本地检查

Python 3.8 及以上即可运行校验工具。它只依赖标准库，默认不写文件。把下方的示例目录替换为本地数据根目录。

```bash
python prepare_cvusa.py /path/to/CVPR_subset
```

如需从坐标建立训练近邻，可额外检查坐标并在当前目录新建一份 JSON 清单。

```bash
python prepare_cvusa.py /path/to/CVPR_subset --check-gps --manifest local_manifest.json
```

- 工具检查划分规模、相对路径、文件存在性和非空性，并检查两个划分内及划分之间是否出现重复的卫星 ID 或重复的全景文件路径。出错时以退出码 1 停止，优先修复提示中的首个错误。
- `--check-gps` 按训练 ID 定位 `all.csv` 中从 1 开始计数的记录，检查第 3、4 列地面经纬坐标的有效性，列顺序为纬度、经度。
- `--manifest` 仅在校验通过后新建文件，拒绝覆盖。各划分记录配对数、图像总字节数和按原始顺序计算的配对路径 SHA-256 摘要。每条记录依次编码卫星相对路径、空字节、全景相对路径、换行符，使用 UTF-8。清单不含图像、路径明文、样本 ID 或坐标。
- 相同的配对摘要可用于比较两次运行的划分和顺序。该摘要不覆盖图像内容。校验工具不会解码图像，也无法单凭数量判断划分是否来自官方版本。

本仓库请执行 `python calc_distance_cvusa.py --data /path/to/CVPR_subset --output runs/gps.npz`，训练时通过 `--gps runs/gps.npz` 读取。具体环境与近邻计算约定见[训练指南](TRAINING.md)。校验工具本身不生成近邻缓存。

运行校验工具的单元测试无需下载数据。

```bash
python -m unittest -v test_prepare_cvusa
```

## 数据集引用

- Workman, Souvenir, Jacobs. [Wide-Area Image Geolocalization with Aerial Reference Imagery](https://doi.org/10.1109/ICCV.2015.451). ICCV 2015.
- Zhai, Bessinger, Workman, Jacobs. [Predicting Ground-Level Scene Layout from Aerial Imagery](https://doi.org/10.1109/CVPR.2017.440). CVPR 2017.
