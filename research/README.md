# StandardMap-Transformer 多模型研究

[快速开始](#快速开始) · [查看研究结果](docs/results/README.md) · [原版 Transformer 实验](https://github.com/lbdslbds/StandardMap-Transformer#readme)

用 Chirikov 标准映射比较 12 种轨迹预测方法。可以分别测量单步拟合、连续预测的误差累积、缺少状态信息时模型利用历史的能力，以及不同参数量、数据规模和计算预算下的效果。支持 Intel XPU、CUDA、Apple MPS 和 CPU。

[实验设计和模型来源](docs/methods.md) · [主实验与跨系统验证](docs/benchmark.md) · [K 扫描与 500 步预测](docs/dynamics.md) · [训练资源与推理成本](docs/resources.md) · [MIT 许可证](LICENSE)

下载项目后，可直接用浏览器打开[研究结果对比页](docs/results/study.html)和[逐步误差曲线](docs/results/report.html)。它们包含离线数据，在 GitHub 上浏览源码时请先下载 HTML 文件。只用 Python 标准库即可从 [CSV 表格](docs/results/)核对统计，另有[权重重放和从训练记录重建全部图表的步骤](docs/reproduce.md)。

## 用 Standard Map 选模型，能得到什么信息？

**它能帮助比较相近预算下的单步预测能力。要选长期预测模型，还需要在目标任务上做递推验证。** 本研究累计完成 [9,242 次训练](docs/reproduce.md#正式训练如何计数)。在其中的同预算复验里，把九种网络配平到约 1.87 万参数，每个任务从头训练，每种网络限时 8 秒。以三个 K 的平均名次预测外部任务的架构排序。

| 目标 | 单步 MSE 的平均 ρ | 只按训练速度预测单步 ρ | 单步置换 p | 50 步 RMSE 的平均 ρ | 有效步数的平均 ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [六个外部模拟系统](docs/compute-transfer.md) | 0.842 | 0.444 | 0.0000331 | 0.662 | 0.735 |
| [三个真实测站](docs/observed.md) | 0.650 | −0.061 | 0.0471 | 0.391 | 0.020 |

ρ 是 Spearman 排名相关系数，越接近 1，两个任务的名次越接近。两组各有一个事先确定的单步检验。测站结果接近 0.05 门槛，12 次训练重复使用同一段测试历史。用标准映射选三个候选后再按目标验证集挑一个，36 次中有 35 次与试遍九种选到同一架构，但三个测站的平均单步误差都没有低于按速度选三种的策略。[按任务看排名](docs/results/study.html#transfer) · [比较选型策略](docs/results/study.html#observed) · [核对速度与时段的影响](docs/transfer-sensitivity.md)

按原记录重放了四个单通道任务的 LSTM，修正测试用 XPU 在小批量递推时的数值偏差。修正后 144 个预算检查点的单步成绩均与原记录相同，多步分数已经 CPU 复核。[原值、修正值和复现步骤](docs/lstm-replay.md)

## 默认训练条件下的模型比较

![12 个模型在三种 K 下的单步 MSE、连续 50 步 RMSE 与有效预测步数](docs/results/overview.png)

在固定宽度和训练预算下，选择性 SSM 在三个 K 上的平均单步 MSE 最低。连续预测 50 步时，K＝0.2 下 MLP 的平均 RMSE 最低，K＝1.5 和 5 下选择性 SSM 的平均 RMSE 最低。深色表示该列内排名靠前。相近的均值可能随采样和设备改变次序，详见[配对检验](docs/results/paired.csv)。

### 按问题查看实验

| 研究问题 | 对比方式 |
| --- | --- |
| [K 越大就越难预测吗](docs/dynamics.md) | 12 档 K、相同初值、有限时间李雅普诺夫指数及真实方程初值扰动对照 |
| [哪种架构适合连续预测](docs/benchmark.md) | 单步拟合、50 步滚动、遮蔽观测、种子配对检验和三个外部动力系统 |
| [标准映射能帮新任务节省选型成本吗](docs/validation.md) | 在三个新系统上先冻结名单，用验证数据选模型，与算力受限的随机候选等策略比较 |
| [同等参数规模和训练时限下，名次还能迁移吗](docs/compute-transfer.md) | 9 种神经网络和线性对照、6 个外部系统、速度排序对照和架构标签全排列 |
| [对真实观测还有参考价值吗](docs/observed.md) | 纽约日最高气温、特拉华河日均流量、旧金山小时水位，按时间切分，比较不同架构和无需训练的对照 |
| [能连续追踪 500 步吗](docs/results/long_survival.csv) | 固定已训练权重，换用新初值，比较 3 个阈值和 9 个预测长度 |
| [扩大模型或数据有用吗](docs/resources.md) | 对每种可调架构交叉改变训练样本和参数量，分别对齐训练轮数、优化器更新次数或计算预算 |
| [每种架构偏好的历史长度和学习率一样吗](docs/preferences.md) | 用 4 个种子选择设置，再用独立的 12 个种子测试固定轮数、16 个种子测试等时间预算。全部历史长度都预测相同的目标 |
| [实际要花多少计算资源](docs/results/study.html) | 直接限时训练、按验证结果单独选配置、实测单条延迟和批量吞吐、训练峰值张量内存 |
| [给定误差目标，哪种配置用时最短](docs/deployment.md) | 按 50 步精度、预测数量、设备与批量计算训练一次再反复推理的成本，并检查留出种子达标率 |

**算力会改变选择。** 在同一块 XPU 上的两轮实测中，K＝1.5 的平均 50 步 RMSE 在 2 秒内均以 RBF-KAN 最低，8 秒内以 MLP 最低，固定 16 轮时以选择性 SSM 最低。4 秒档的第一名由 RBF-KAN 变为 MLP，复测均值仅差 0.0008 弧度。8 秒内这三个模型的差异都没有通过全模型配对检验的多重比较校正。大档约 23.4 万参数时，同一批量下选择性 SSM 和 MLP 的单次更新耗时分别相差约 47.5 倍和 51 倍。参见[全部架构的训练时间、延迟和峰值张量内存](docs/resources.md)。

**单条预测优先试 CPU，大批量再比较 XPU。** 在本次实验中，60 组单条预测的三轮对比均以 4 线程 CPU 更快。大档模型一次递推 128 条轨迹、每条 500 步时，9 种网络有 7 种的 XPU 汇总延迟更短。选择性 SSM 从 CPU 5.40 秒降至 XPU 0.75 秒，MLP 两者均约 0.15 秒。[整段预测耗时与波动范围](docs/resources.md#连续预测的实际用时)

**增加数据的作用取决于训练预算。** 训练集扩大 8 倍时，固定 16 轮的 54 组神经网络对照都改善了平均 50 步误差。固定 768 次更新后有 36 组改善，误差降幅中位数从 0.1500 弧度降到 0.0030。Transformer 在 K＝5 时同时扩大模型和数据后排第二，在 K＝0.2 和 1.5 时平均误差上升。不同网络的结论见[规模、数据量和训练轮数对照](docs/resources.md#分开改变参数量数据量和训练轮数)。

**同一设置会掩盖部分架构的优势。** 每个架构和 K 单独用验证数据选择窗口长度和学习率，再在 12 个新种子上训练 16 轮，30 组中 27 组平均误差下降，9 组通过多重比较校正。K＝0.2 时 Transformer 从 0.9666 降至 0.5990 弧度，K＝1.5 时 LSTM 从 1.2743 降至 1.1842 弧度。联合选择同时增加了计算开销。[每种架构的设置与成本](docs/preferences.md)

**各自调参后再给相同时间，结果也会改变。** 10 个模型、3 个 K、2 / 4 / 8 秒三档时限分别选窗口和学习率，随后用 16 个新种子测试。90 组配对中有 65 组平均误差下降，其中 23 组通过多重比较校正。CfC、LTC 和 minGRU 在各自九个条件下均有改善。8 秒时，三档 K 的平均误差分别以 MLP、LSTM 和选择性 SSM 最低。九个条件下第一名与第二名的差异均未通过校正。[逐模型配对结果和计时波动](docs/preferences.md#单独调参后哪些架构在相同时限内改善)

**长期跟踪仍很难。** 684 次规模训练的权重在新初值上递归预测 500 步，K＝0.2、1.5、5 时，从未超过 0.3 弧度阈值的比例最高分别是 2.21%、4.04%、1.43%。给出标准映射的方程形式、只拟合 K 的单精度对照分别达到 100%、29.98%、1.92%。两组使用不同的测试初值，方程对照额外使用了物理知识，详见[500 步预测及精度对照](docs/dynamics.md)。

**标准映射的单步排名在六个外部系统上较一致。** 在固定宽度和 16 轮训练下，10 个架构的单步误差排名与六个外部系统的 Spearman 相关为 0.681 至 0.997，选择性 SSM 在六个系统的单步均值都排第一。50 步误差排名的相关范围扩大到 0.261 至 0.939，第一名有五种。见[六种系统与三项指标](docs/validation.md#补充分析二-什么指标在六种系统上较一致)。

**排名相近并不保证选型成功。** 在得到 Hénon、Rössler 和 Mackey–Glass 的结果之前，先按标准映射的 50 步成绩冻结选择性 SSM、MLP、RBF-KAN 三个候选，用目标验证集选出一个再测试。相对随机试三种的期望，Mackey–Glass 上误差显著更低，Rössler 上未检出差异，Hénon 上显著更高。与全部试完十种相比，三个任务的训练和选型验证共节省约 63% 的时间，但在 Hénon 和 Rössler 上误差明显升高。详见[480 次独立训练及 12 项校正检验](docs/validation.md)。

## 快速开始

使用 Python 3.13 及以上版本，推荐 3.15。项目固定了 PyTorch 2.16.0、NumPy 2.5.5 和 Matplotlib 3.11.2。不同硬件通过安装不同的 PyTorch 构建来选择后端。

从 GitHub 克隆后，请先进入 `research/`。本文和研究文档中的“项目根目录”都指包含 `pyproject.toml` 和 `standard_map/` 的目录。请在这里单独创建虚拟环境，使用本目录的 `requirements.txt`。

```sh
git clone https://github.com/lbdslbds/StandardMap-Transformer.git
cd StandardMap-Transformer/research
```

已有独立研究源码包时，直接进入包内含 `pyproject.toml` 的目录。可先运行 `python -S -m scripts.verify_results` 离线复算公开表格，无需安装训练依赖。训练日志和模型权重另存。

### Windows 和 Intel XPU

在研究项目目录中使用 PowerShell。先从 PyPI 装 Jinja2 及 MarkupSafe，避免部分 Python 版本在专用索引上找不到轮子。下面的步骤已在 Python 3.15 和 Intel XPU 上验证。

```powershell
py -3.15 -m venv .venv-xpu
.\.venv-xpu\Scripts\python.exe -m pip install "Jinja2>=3.1.6" --index-url https://pypi.org/simple
.\.venv-xpu\Scripts\python.exe -m pip install "torch==2.16.0+xpu" --index-url https://download.pytorch.org/whl/xpu
.\.venv-xpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-xpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.xpu.is_available())"
.\.venv-xpu\Scripts\python.exe standard_map_transformer.py --device xpu --models all --quiet
```

已有 XPU 环境时直接运行最后一行即可。若检测结果为 `False`，请核对运行脚本的解释器、PyTorch 构建和 [Intel GPU 驱动要求](https://docs.pytorch.org/docs/2.16/notes/get_start_xpu.html)。无需安装 Intel Extension for PyTorch。

若在 Windows 上用 `--window 1` 训练 Transformer 遇到 Triton 缓存权限或找不到 C++ 编译器的错误，可在当前 PowerShell 窗口启动 Python 前设置 `$env:TORCH_DISABLE_NATIVE_JIT = "1"`。这项配置保留 XPU 计算。详见[窗口实验的环境与复现设置](docs/preferences.md#复现)。

### CPU 和其他设备

以下命令中的 `python` 指所选虚拟环境的解释器。Windows 可直接使用 `.\.venv\Scripts\python.exe`，Linux 和 macOS 可使用 `.venv/bin/python`。

```sh
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python standard_map_transformer.py --device cpu --models mlp gru ltc cfc transformer --epochs 3
```

Linux 仅使用 CPU 时，可先执行 `python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu`。CUDA 用户请先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择兼容驱动的 2.16.0 构建。默认 `--device auto` 按 CUDA、XPU、MPS、CPU 顺序选择。明确指定的设备不可用时程序会报错。

## 做一次比较

```sh
# 默认只训练 Transformer。所有图片在训练后保存，无需关闭窗口
python standard_map_transformer.py

# 先检查整条流程。这个规模只适合验证代码能否运行
python standard_map_transformer.py --models all --epochs 1 --trajectories 16 --test-trajectories 8 --steps 30 --window 4 --horizon 20 --layers 1 --hidden 16 --quiet

# 为不同 K 分别从头训练，在相同种子下比较
python standard_map_transformer.py --models all --k 0.2 1.5 5 --seeds 101 102 103 --save-models --output-dir results/study

# 保持目标、数据和窗口长度不变，遮蔽部分历史信息
python standard_map_transformer.py --k 1.5 --models mlp gru ltc cfc ssm transformer --observation full angle last-angle --seeds 101 102 103

# 按参数量配平，实际量随隐藏宽度和注意力头数离散变化
python standard_map_transformer.py --k 1.5 --models all --parameter-budget 19228 --layers 1 --window 8

# 只扩大训练集，保留相同种子下的原验证集和测试集。比较第 2、8、16 轮预算
python standard_map_transformer.py --models mlp cfc ssm transformer --train-multiplier 2 --epochs 16 --checkpoint-epochs 2 8

# 换一种映射，用同一套环面误差从头评估
python standard_map_transformer.py --system harper --k 1.5 --models mlp gru kan transformer --epochs 3

# 仅模拟相空间。省略 --output 可交互显示
python visualize_standard_map.py --k 1.5 --steps 1000 --trajectories 10 --output results/phase.png
```

用 `python standard_map_transformer.py --help` 查看全部参数。执行 `python -m pip install .` 也可安装 `standardmap` 命令，与脚本使用相同的参数。

| 模型标识 | 预测方法 |
| --- | --- |
| `persistence`、`drift` | 保持当前状态、按无扰动自由转子前进。两者均无需训练 |
| `linear`、`mlp` | 对展平的正余弦历史做线性回归或多层非线性回归 |
| `gru`、`lstm`、`mingru` | 门控循环网络、长短时记忆网络和简化门控循环网络 |
| `ltc`、`cfc` | 两种液态网络，分别采用半隐式数值积分和闭式时间门控 |
| `ssm` | 参考 Mamba 的选择性状态空间模型，使用纯 PyTorch 扫描 |
| `kan` | 使用高斯径向基和可学习带宽的 KAN 变体 |
| `transformer` | 带正弦位置编码的 Transformer 编码器 |

## 如何读结果

默认输出到 `results/<时间戳>/`。指定的目录内若已有实验，会新建时间戳子目录。多个 K 或多种观测条件会分别保存到 `k-<K>-<观测>/`。

- **先打开 `report.html`**。可在本地切换条件、勾选曲线、拖动步长和排序。使用 `--no-plots` 只导出数据，`--show` 会在训练完成后显示图形。
- `config.json` 记录种子、数据规模、超参数和实际运行设备。`metrics.csv` 保留每个模型、每个种子的分数与最佳轮次，`summary.csv` 给出跨种子的均值和标准差。多条件总表为 `benchmark.csv`。
- 在新实验的这三张成绩表中，`updates` 是每次训练的更新次数，`train_windows` 是累计处理的训练样本数，包含重复轮次。每个样本的主要前向乘加量为 `projection_macs`，整次训练前向的估计为 `train_forward_gmacs`。批次不足时按实际样本数计算。报告可按训练秒数或前向乘加排序。两种指标分别反映[实测时间与部分理论计算量](docs/resources.md#硬件测量)。
- `horizon.csv` 给出每个预测步的 RMSE。`trajectories.csv` 记录每条测试轨迹的有限时间李雅普诺夫指数、RMSE 和有效预测步数。`history.csv` 仅记录可训练模型的训练与验证损失。
- 多种子时，`rank_agreement.csv` 衡量可训练模型排名的稳定性，`pairwise.csv` 比较所有可训练模型对。包含 Transformer 时，`paired.csv` 另行报告相对它的配对差、胜负次数和 Holm 校正后的双侧符号检验结果。
- 指定 `--checkpoint-epochs` 时，`budgets.csv` 记录各训练上限的更新次数、累计时间、验证和测试分数。所有权重按验证集损失选择，训练结束后统一评估。
- 默认每轮选权并调整学习率。用 `--selection-interval N` 限定每 N 轮做一次决策，仍记录逐轮验证损失。若检查点早于首个决策点，只在已完成轮次中临时选权，后续比较从首个正式决策点开始。
- `data.png`、`comparison.png`、`forecast.png` 和 `learning.png` 展示训练分布、模型对比、固定测试样例和训练曲线。样例取第一个种子的第一条测试轨迹，全部指标使用完整测试集。绘图样本会另存至 `example.npz`。

**单步和多步的预测起点不同。** 单步使用每个窗口的真实历史，多步只读取每条测试轨迹开头的一个窗口，之后递归使用预测值。两个坐标均取模 2π。报告中的全程 RMSE 同时汇总两坐标、全部测试轨迹和整个预测区间，不等于最后一步 RMSE。

### 复测保存的模型

若同时取得研究源码包和主实验权重包，把两个包解压到同一父目录。两者共用 `StandardMap-Transformer/` 目录。主实验权重位于 `results/main/`，分别对应三个 K、12 个训练种子和 10 种可训练方法，两种固定规则直接按公式生成。可在项目根目录用以下命令复测原先的 432 组分数。切换设备或软件版本可能改变浮点运算结果。

```sh
python -m standard_map.retest results/main/k-0.2-full results/main/k-1.5-full results/main/k-5.0-full --device cpu --offset 0 --output results/replay_all.csv
```

若使用自己训练的权重，以下示例沿用前面命令的目录。

```sh
# 重放原测试集，目录由上面的多 K 示例生成
python -m standard_map.retest results/study/k-1.5-full --offset 0 --output results/replay.csv

# 不重新训练，换一批初值并增加轨迹数
python -m standard_map.retest results/study/k-1.5-full --offset 10000 --test-trajectories 256 --output results/fresh.csv

# 用同一组权重预测 500 步，检查不同长度和三个误差阈值
python -m standard_map.long_horizon results/study/k-1.5-full --horizons 10 50 100 500 --output-dir results/extended

# 也可以用现有表格重新生成离线报告
python -m standard_map.report results/study --output results/study/report.html
```

复测需要原训练命令带 `--save-models`。可以用 `standard_map.retest.load_predictor(path)` 直接加载单个权重文件。输入形状为 `[批量, 窗口长度, 2]`，输出为 `[批量, 2]`，坐标顺序始终为 `(I, θ)`。

### 按同一训练时限比较模型

下面是小规模示例。计时实验先预热、重新初始化，然后在相同时间内训练。每个时限只保留完整轮次内验证损失最低的权重。输出还包含 16 轮固定预算的对照。

```sh
python -m scripts.run_timed --models mlp cfc --seeds 51 52 --k 1.5 --limits 2 4 --output-dir results/quick-time

# 全部 10 个可训练模型，参数量接近，训练集扩大两倍，各限时档共享训练过程
python -m scripts.run_timed --device xpu --k 1.5 --seeds 61 62 --parameter-budget 18698 --train-multiplier 2 --limits 2 4 8 --output-dir results/matched-time
```

打开对应目录的 `summary.csv`。每个 K、预算、模型各一行，`available` 为该模型完成至少一轮的种子数，`paired` 为全部模型都完成的种子数。只有共同种子进入误差、耗时、前向乘加和更新次数统计，空值表示无可比结果。用 `--epochs` 改固定轮数对照。总运行时间包含预热、跨过最晚时限的轮次、固定轮数对照和测试。线性模型没有可调宽度，保持其原有规模。

在研究项目目录运行脚本。复现所有架构的规模扫描需要较长时间，具体设置和输出见[计算成本与规模实验](docs/resources.md)。

### 按精度目标估算训练与反复推理的时间

在项目根目录执行下列命令，利用已有测量为十种架构分别选配置，无需训练。例子要求 K＝1.5、50 步验证 RMSE 均值不超过 1.20 弧度。训练一次，在测试用 XPU 上每批预测 128 条，共 12,800 条。

```sh
python -S -m scripts.deployment --k 1.5 --max-rmse 1.20 --device xpu --batch 128 --paths 12800
```

这里的时间是实测训练耗时和按批量估算的推理耗时之和。可用 `--rule all` 要求每个校准种子都达标，也可限制训练前向乘加量、峰值张量内存和整批延迟。结果附有六次留出测试的达标次数。[全部 72 种情景和限制条件](docs/deployment.md)

## 开发与验证

在研究项目目录运行 `python -m scripts.verify_results` 即可核对随项目提供的实验数字。只需 Python 标准库，无需重新训练。脚本从逐种子表格复算均值、总体标准差、配对检验、跨系统排名相关、时间覆盖和按预算选型结果。原始模拟与训练的复现命令见各实验页面。

```sh
python -m pip check
python -m unittest discover -s tests -v
```

测试覆盖映射方程、周期边界、轨迹划分、观测遮蔽、模型梯度、最佳权重恢复、参数匹配和多条件比较。在支持 XPU 或 CUDA 的环境中还会对对应后端执行模型测试。

在维护离线报告时，可额外用 Node.js 24 和 jsdom 测试交互。以下命令在 PowerShell 中运行。测试覆盖报告内的条件、排序、步长、配对比较和预算选项。jsdom 执行页面脚本并检查文档结构，无法替代真实浏览器的版面检查。查看报告本身无需安装 Node.js。

```powershell
npm install --prefix .venv/report-tests --ignore-scripts --no-save --package-lock=false jsdom@27.4.0
$env:NODE_PATH = (Resolve-Path '.venv/report-tests/node_modules').Path
node --test tests/reports.cjs
```

`standard_map_transformer.py` 保留原脚本入口与主要函数。模拟和分窗在 `standard_map/data.py`，网络在 `models.py` 与 `sequence.py`，训练和评估在 `training.py` 与 `evaluation.py`，实验编排和统计在 `experiment.py` 与 `benchmark.py`。原始脚本使用不同的划分、输入表示和指标定义，历史分数不可与本版直接横向比较。
