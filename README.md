# StandardMap-Transformer

用 Chirikov 标准映射生成轨迹，观察模型如何预测下一步，以及误差如何随连续预测累积。

| 想做什么 | 从哪里开始 | 运行目录 |
| --- | --- | --- |
| 训练一个 Transformer，查看训练曲线、相空间和预测轨迹 | [原版安装与运行](#安装) · [示例图](#结果展示) | 仓库根目录 |
| 比较 12 种预测方法，复算实验结果或查看离线报告 | [多模型研究](research/README.md) · [快速开始](research/README.md#快速开始) · [复算方法](research/docs/reproduce.md) | `research/` |

两套实验各有自己的训练入口和 `requirements.txt`，请在对应目录使用独立的 Python 环境。原版直接输入 `(I, θ)`，随机划分滑动窗口，使用最后一轮的模型。研究项目用正余弦表示周期状态，按整条轨迹划分数据，并根据验证集选择权重。两套实验的误差定义也有差异，分数不能直接比较。

模拟、分窗、递推预测和相空间绘图共用一套实现。请保留完整仓库目录。运行原版只需安装根目录的依赖。需要最初的单文件脚本时，可下载 [v0.0.1](https://github.com/lbdslbds/StandardMap-Transformer/tree/v0.0.1)。

## 项目概述

标准映射常用于研究哈密顿系统中的混沌现象。下文介绍根目录的原版实验。它用一个 Transformer 学习系统动力学，在新生成的轨迹上评估单步和多步预测，并绘制真实轨迹与预测轨迹的对比图。

## 安装

克隆仓库，在根目录为原版创建虚拟环境。建议使用 Python 3.12。

```bash
git clone https://github.com/lbdslbds/StandardMap-Transformer.git
cd StandardMap-Transformer
python -m venv .venv
```

在 Windows PowerShell 中执行 `.\.venv\Scripts\Activate.ps1`，在 Linux 中执行 `source .venv/bin/activate`。激活环境后安装依赖，原版的 `requirements.txt` 指定了 PyTorch 2.6.0 的 CUDA 12.6 构建。

```bash
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

## 使用方法

在仓库根目录运行主脚本。

```bash
python standard_map_transformer.py
```

脚本会生成训练数据，训练 Transformer，评估预测误差并显示图表。

只想查看相空间时，运行 `python visualize_standard_map.py` 即可。也可以指定参数并把图保存到文件，无需训练模型。

```bash
python visualize_standard_map.py --k 1.5 --steps 1000 --trajectories 10 --output results/phase.png
```

## 主要参数配置

可在 `standard_map_transformer.py` 中调整混沌参数、网络结构和训练设置。

```python
# 混沌参数
K = 0.2  # Chirikov参数，控制混沌程度

# 模型参数
D_MODEL = 128       # Transformer的隐藏层维度
NHEAD = 8           # 注意力头数
NUM_LAYERS = 4      # Transformer编码器层数
DIM_FEEDFORWARD = 512  # 前馈网络维度
DROPOUT = 0.1       # Dropout率

# 训练参数
EPOCHS = 50         # 训练轮数
LEARNING_RATE = 1e-4  # 学习率
BATCH_SIZE = 128    # 批量大小
```

## 项目结构

- [standard_map_transformer.py](standard_map_transformer.py) 保留原版的随机采样、模型、训练和评估流程，复用[轨迹模拟与分窗](research/standard_map/data.py)和[递推预测](research/standard_map/evaluation.py)。
- [visualize_standard_map.py](visualize_standard_map.py) 从根目录调用[共用绘图脚本](research/visualize_standard_map.py)。
- [requirements.txt](requirements.txt) 列出原版的依赖及其版本。
- [research/](research/README.md) 包含多模型实验的代码、依赖、数据、测试和研究报告。

## 结果展示

图中依次展示初始训练数据的分布与样例轨迹、训练与验证损失、单条轨迹在相空间和时间序列上的预测结果，以及预测误差随时间的变化。

![初始数据](https://github.com/user-attachments/assets/2567430a-409f-4ac6-9117-b395958ea60b)
![训练与验证损失](https://github.com/user-attachments/assets/4ac9f97b-b51a-4bde-a88b-34da133f6f60)
![预测结果](https://github.com/user-attachments/assets/a3b568d9-5794-4b69-9889-1b05b942a143)

### 相空间轨迹

![标准映射的相空间轨迹](https://github.com/user-attachments/assets/6b8a4e2e-cb20-4949-8047-0d554b056da7)

## 性能指标

原版用均方误差（MSE）评估单步预测。多步预测分别报告作用量 I 和角度 θ 的均方根误差（RMSE）及 Pearson 相关系数。计算角度误差时考虑 2π 周期。

## 扩展应用

可以修改原版的 K 值，观察混沌程度如何影响预测难度。要比较多种架构或评估长期预测，参见 [多模型对比](research/docs/benchmark.md) 和 [K 扫描与 500 步预测](research/docs/dynamics.md)。

## 贡献

欢迎提交 issue 或 pull request，请注明涉及原版实验还是 `research/`。

## 许可证

[MIT License](LICENSE)
