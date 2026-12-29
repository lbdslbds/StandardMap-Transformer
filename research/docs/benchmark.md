# Standard Map 能评估哪些预测能力？

[返回首页](../README.md) · [方程与指标](methods.md) · [K 扫描与长期预测](dynamics.md) · [参数、数据和算力](resources.md) · [本地交互报告](results/report.html)

**标准映射适合比较受控条件下的预测能力。** 它有可校准的误差、可以重复的模型差异，还能用遮蔽观测区分模型利用历史的能力。另两个环面映射的模型排名与标准映射较一致。三维 Lorenz-63 上排名相关性下降，领先的架构也有变化。若要预测其他系统上的实际误差或最优模型，仍需在目标系统上训练和测试。

本页使用早期的统一宽度实验。要判断一次评测是否足以筛掉候选，请同时看[在新方程上实际选型的结果](validation.md)、[九种网络配平参数量和训练时限的复验](compute-transfer.md)和[三个真实测站的时间外回测](observed.md)。排名相关高时，候选名单仍可能漏掉最适合递推的模型。

## 从可验证的答案开始

独立的 [CPU 校准实验](results/controls.csv) 使用 4 个种子，每个种子 2,048 条测试轨迹。[推导](methods.md)给出两个对照的总体期望。

| 对照 | 理论值 | 实测均值 |
| --- | ---: | ---: |
| 完整观测，K＝0，自由转子 50 步 RMSE | 0 | 0.00000330 |
| 完整观测，K＝0.2，自由转子单步 MSE | 0.020 | 0.02002 |
| 完整观测，K＝1.5，自由转子单步 MSE | 1.125 | 1.12190 |
| 仅末次角度，K＝0、0.2、1.5、5，单步 MSE | π²/3 ≈ 3.28987 | 四组均值在 3.28268–3.29794 |

这几项分别检查迭代方向、周期误差和信息泄漏。K＝5 的扰动可超过 π，不能套用自由转子单步误差 K²/2 的公式。

## 主实验

在 Windows、Intel XPU、Python 3.15.3、PyTorch 2.16.0+xpu 和 NumPy 2.5.5 上运行。每个 K 和每个种子都从头训练。12 种方法、3 档 K、12 个相同编号的配对种子，共 432 组评估，其中 360 组涉及训练。

- 每个种子分配 153 条训练、39 条验证、128 条独立测试轨迹。轨迹长度为 96，每个输入窗口长 8。三个集合分别有 13,464、3,432、11,264 个单步窗口。
- 固定宽度 64，序列模块 1 层，Transformer 4 个头。每个训练任务运行 16 轮，批量 512，初始学习率 0.002，dropout 0.05。各模型的实际参数量不同。
- 单步指标使用真实历史。连续预测只给定开头 8 个状态，随后每一步都使用此前的预测。主指标是前 50 步全程的圆周 RMSE，单位为弧度。有效步数从第 1 步开始累计，首次超过 0.3 弧度就停止，最多 50 步。

![每列深色表示该列排名靠前，图中是 12 个种子的均值](results/overview.png)

| K | 单步 MSE 最低 | 50 步 RMSE 最低，均值 ± 标准差 | 最长平均有效步数 | Transformer 的 50 步 RMSE |
| ---: | --- | --- | --- | ---: |
| 0.2 | 选择性 SSM，0.0000728 | MLP，0.5390 ± 0.0786 | MLP，31.63 | 0.9535 |
| 1.5 | 选择性 SSM，0.000265 | 选择性 SSM，1.2135 ± 0.0660 | 选择性 SSM，17.83 | 1.2490 |
| 5 | 选择性 SSM，0.00176 | 选择性 SSM，1.7219 ± 0.0157 | 选择性 SSM，3.65 | 1.7282 |

[各模型全部均值与标准差](results/benchmark.csv) · [逐种子结果](results/seeds.csv)

单步误差小，不一定能保持长期稳定。例如 K＝0.2 时选择性 SSM 的单步 MSE 约为 MLP 的三分之一，但 50 步 RMSE 为 0.808，高于 MLP 的 0.539。液态网络也表现不同，CfC 在三档 K 下的平均有效步数分别为 18.67、8.12、0.75，LTC 为 15.95、3.07、0.17。这里没有测试不规则时间间隔。

### 效果有多稳定？

下表的前两列比较训练种子。每个种子内先对 10 个可训练模型排名，再对 66 个种子对的 Spearman 相关系数求平均。后两列固定权重，比较**跨种子均值**的排名。重新采样的测试集每个种子有 256 条轨迹，初值与原实验独立。

| K | 跨种子单步 MSE | 跨种子 50 步 RMSE | 50 步 RMSE，XPU 原测与 CPU 重放 | 50 步 RMSE，XPU 原测与 CPU 新初值 |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.962 | 0.871 | 1.000 | 1.000 |
| 1.5 | 0.983 | 0.800 | 0.988 | 1.000 |
| 5 | 0.975 | 0.814 | 0.988 | 0.976 |

平均排名比单个种子的排名稳定。[种子对相关系数](results/rank_agreement.csv)只用于描述稳定性，种子对不相互独立。[权重复测](results/retest.csv)中，K＝1.5 时选择性 SSM 与 RBF-KAN 的 50 步 RMSE 在 XPU 上分别为 1.2135 和 1.2153，在相同测试集上改用 CPU 重放为 1.2150 和 1.2140。混沌系统会放大浮点差异，接近的名次需要谨慎解读。

### 两种比较范围

- [以 Transformer 为参照](results/paired.csv)。11 种方法乘 3 个 K，共 33 个配对检验，Holm 校正后 21 项低于 0.05。MLP 在 K＝0.2 下每个种子的全程误差都更低，在 K＝5 下每个种子都更高，两项校正后 p 均为 0.0161。选择性 SSM 的均值虽在三个 K 上都更低，三项校正后 p 分别为 0.076、0.386、0.386。
- [所有可训练模型两两比较](results/pairwise.csv)。每个 K 有 45 对，联合校正 135 项，12 个种子下即使全部同向，双侧精确符号检验的最小 Holm 校正值也为 0.0659。该范围内没有通过 0.05 阈值的比较。另有独立的 [16 种子等时间与等轮数实验](resources.md)用于检验全部架构。

两种检验回答的问题不同，不能事后挑选较有利的校正范围。表中均值用于描述效果大小，双侧符号检验只使用每个种子中差异的方向。

## 为何要分别比较历史、容量和轨迹难度

### 只改变可见信息

K＝1.5，取相同的 101–106 号种子。三列均为单步圆周 MSE。网络输出始终为两个坐标，输入形状和计算量基本相同。

| 方法 | 完整历史 | 只有角度历史 | 只有最后一个角度 |
| --- | ---: | ---: | ---: |
| MLP | 0.002278 | 0.005473 | 3.300 |
| GRU | 0.010537 | 0.027050 | 3.317 |
| LTC | 0.097709 | 0.342762 | 3.278 |
| CfC | 0.005539 | 0.009166 | 3.293 |
| 选择性 SSM | 0.000268 | 0.000483 | 3.276 |
| RBF-KAN | 0.002199 | 0.003078 | 3.276 |
| Transformer | 0.000553 | 0.004719 | 3.242 |

相邻两个角度足以恢复当前作用量。保留 8 个角度时，各模型恢复状态的能力差异明显。只给末次角度时，10 个可训练模型的均值都回到了 3.24–3.32，接近信息不足时的理论值。[观测对照表](results/observations.csv)

### 只调整宽度以匹配参数量

原实验中 MLP 有 6,532 个参数，Transformer 有 59,268 个。将两者分别调整到 19,243 和 19,228 个参数，再用相同的 12 个种子复查。

| K | 等宽 MLP 胜出次数 | 配平后 MLP 胜出次数 | 配平后 MLP / Transformer 的 50 步 RMSE |
| ---: | ---: | ---: | ---: |
| 0.2 | 12/12 | 12/12 | 0.4427 / 0.8438 |
| 5 | 0/12 | 3/12 | 1.7409 / 1.7349 |

K＝5 时平均差从 0.0300 缩至 0.0060。该两组[事后复查](results/reversal.csv)中，K＝5 的双侧符号检验 p＝0.146，无法据此确定两者的强弱。K＝1.5 的[九模型实验](results/matched.csv)使用 6 个种子，实际参数量在 19,004–19,452。MLP、RBF-KAN、选择性 SSM 的平均 RMSE 为 1.196、1.203、1.205。参数量接近时计算成本仍可能相差很大，另见[资源实验](resources.md)。

### 在相同 K 内区分轨迹

在 K＝1.5 下，每个种子按真实未来 50 步的有限时间李雅普诺夫指数排序，比较最低和最高的各 32 条轨迹。选择性 SSM 的有效步数从 37.06 降至 7.14，Transformer 从 31.48 降至 6.07，LTC 从 6.15 降至 1.18，CfC 从 18.52 降至 3.14。这个[分组](results/sensitivity.csv)只用于事后解释，预测时不可获取未来指数。

## 在其他系统上检验排序

先在三档标准映射上分别按种子均值排名，然后等权平均各模型的名次。将这份固定排序与其他三个动力系统上**从头训练**的 10 个模型的排序做 Spearman 相关分析。未迁移模型权重，也未根据目标系统调参。

| 目标系统 | 单步 MSE | 50 步 RMSE | 有效步数 | 50 步 RMSE 相关系数的种子重采样区间 |
| --- | ---: | ---: | ---: | --- |
| Kicked Harper，K＝L＝1.5 | 0.948 | 0.939 | 0.964 | 0.845–0.976 |
| Arnold 猫映射 | 0.997 | 0.770 | 0.842 | 0.600–0.829 |
| Lorenz-63，采样间隔 0.05 | 0.681 | 0.697 | 0.697 | 0.593–0.766 |

重复 4,000 次重采样，每次以整个种子为单位，标准映射在不同 K 之间保持配对，目标系统随机流独立。表中为第 2.5 和第 97.5 百分位，只描述种子引起的波动。逐个去掉一种模型并重算两边排名，50 步误差相关系数范围分别为 0.917–0.979、0.711–0.849 和 0.633–0.753。[统计量](results/transfer.csv) · [逐模型名次](results/transfer_ranks.csv) · [辅助实验逐种子数据](results/auxiliary_seeds.csv)

Kicked Harper 的前三名是 RBF-KAN、MLP、选择性 SSM，猫映射的前三名是选择性 SSM、Transformer、MLP。两种系统都和标准映射共享二维、保面积、周期边界与无测量噪声等条件。

**换成三维非周期的 Lorenz-63 后，单步误差仍以选择性 SSM 最低，但 50 步误差排名降至第四。** 以独立的 801–812 号种子从头训练，平均 50 步 RMSE 最低的三种架构为 LSTM（0.4933）、MLP（0.5067）和 GRU（0.5683），SSM 为 0.7111。LSTM 与 MLP 的种子间标准差分别为 0.132 和 0.088，不能凭均值次序断言二者有稳定差异。此处单位为各坐标训练集标准差，不可与环面误差的绝对值直接比较。

[Lorenz-63 的生成与评估规则](methods.md#非周期对照) · [模型均值](results/lorenz.csv) · [逐种子结果](results/lorenz_seeds.csv) · [归一化参数](results/lorenz_normalization.csv)

三组外部结果都无法覆盖测量噪声、未知采样间隔或真实业务。尤其是完整状态实验，最后一个状态已包含下一步所需的全部信息，无法单独评估长上下文记忆。

## 标准映射能否缩小模型选择范围？

另做一个探索性的筛选检验。只取主实验的 **107–112 号种子**，防止与 K 扫描中 101–106 号种子共用初值。按三个 K 的 50 步 RMSE 等权平均名次，从 10 个可训练模型中固定选出选择性 SSM、RBF-KAN、MLP。后两者并列。下列所有目标都使用同一份候选名单，不根据目标成绩更改顺序。由于部分目标结果在设计检验时已经可见，另在三种全新系统上做了[前瞻验证](validation.md)。其中只有 Mackey–Glass 支持预期的优势，Hénon 出现了反例。

考察候选能否包含目标实验中**实测均值**最低的模型，以及候选中的最低均值比全体最低值多多少。作为参照，枚举 10 个模型中任取 3 个的全部 120 种组合，计算随机候选集的平均差距。这个比较假设有能力在目标系统上继续测试候选，给出筛选可能达到的表现。不同预测任务的差距单位和难度不同，不对它们直接求平均。

在 Kicked Harper 上，仅选源任务第一名 SSM 会比目标最佳的 RBF-KAN 多 0.1723 弧度。三个候选则恰好覆盖目标前三名。猫映射上 SSM 仍为第一名，三个候选覆盖了目标前三名中的两种。两个系统随机选三种的平均差距分别为 0.1236 和 0.0063 弧度。后者即使选错名次，误差也可能很接近。

在主实验之外的 9 档 K 上，前三候选覆盖了全部 9 档的实测最佳可训练架构，单独选择 SSM 只命中 4 档。各档完整排名相关为 0.683–0.927。把 9 档 K 等权平均，仅选 SSM 的差距为 0.0980 弧度，随机选三种再取其中最好的平均差距为 0.0705 弧度，固定的三候选差距为 0。9 档共享测试初值与训练种子，也都使用同一映射，不能视为 9 个独立的外部任务。

Lorenz-63 是一个反例。候选名单没有包含第一名 LSTM，只覆盖了目标前三名中的 MLP。直接选 SSM 的平均误差差距是 0.2179 个标准化单位。继续测试三个候选后，MLP 的差距为 0.0135，随机三候选的平均差距为 0.0974。这个筛选检验只用六个源种子，相关系数与上方十二种子表不同。

[各条件排名、候选与误差差距](results/screening.csv) · [筛选实现](../scripts/screening.py)

### 计算预算改变后名单还能用吗？

在两轮各 12 个限时或等轮数条件、12 个按验证表现选规模的条件，以及 12 个按实测时限选规模的条件中，固定的三个候选都包含实测均值第一名。只选 SSM 时四组分别命中 3、2、6、3 个条件。每组中的条件使用了相同的训练过程或测试轨迹，两次计时还使用了相同种子，不能合起来当作 48 个独立样本。

按实测时限选规模时，完整排名和源排名的相关系数范围为 0.122–0.890，去掉线性模型后为 0.135–0.866。候选覆盖了领先模型，依然可能把其余模型的次序排错。该统计使用测试均值检查名单的覆盖情况。另见[只用验证集做最终选择的前瞻检验](validation.md)，其中将挑选过程的成本也计入对照。

### 跨过不同计算预算和预测时长

同一份标准映射三候选名单还用于以下 45 个条件。各行只比较同一组测试种子上的模型。相关系数计算全部 10 个架构的平均误差名次。表中的“命中”指候选里有实测均值第一名。

| 目标条件 | 三候选命中 | 仅选 SSM 命中 | Spearman 相关范围 |
| --- | ---: | ---: | ---: |
| 计入搜索的三档乘加预算 × 3 档 K | 9 / 9 | 4 / 9 | 0.646 至 0.866 |
| 窗口与学习率四种选择规则 × 3 档 K | 12 / 12 | 8 / 12 | 0.744 至 0.921 |
| 4 种规模和数据组合 × 3 档 K，新初值 50 步 | 12 / 12 | 8 / 12 | 0.470 至 0.902 |
| 相同权重和初值，延长至 500 步 | 7 / 12 | 2 / 12 | −0.378 至 0.640 |

**预测时长一变，名单可能失效。** 前两行检验资源约束和模型设置。后两行按相同权重、相同初值重放，区别只有计分长度。50 步延长至 500 步后，K＝1.5 的四个条件都由线性模型取得最低累计 RMSE，它却很快偏离真实轨迹。K＝5、大参数、小数据时领先者变成 CfC，源排名与目标排名的相关系数为 −0.378。三个候选中最低的误差比 CfC 高约 0.0026 弧度，名次差异对实际误差的影响很小。

把这 12 个 500 步条件等权平均，三候选中最好者比十个模型中最好者高 0.0098 弧度。随机挑三种再取最好的平均差距为 0.0208 弧度。这个比较借助了目标测试均值，实际使用时仍要根据验证数据选择。另见[长期跟踪、误差饱和与分布诊断](dynamics.md)。

### 单独调参后，三候选还够吗？

在新的[独立限时测试](preferences.md#限时内的架构选择)中，再检查三个 K 与三档时限的组合，共有 9 个默认设置和 9 个分别调优的条件。各条件使用相同的 16 个新种子，每个架构都用自己的验证数据选配置。

| 配置规则 | 三候选命中 | 仅选 SSM 命中 | 10 个模型的排名相关范围 | 三候选平均差距 | 随机三选平均差距 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定窗口与学习率 | 9 / 9 | 2 / 9 | 0.774–0.945 | 0.0000 | 0.0763 |
| 分架构、K 和时限选择 | 7 / 9 | 2 / 9 | 0.683–0.903 | 0.0037 | 0.0672 |

调优后漏掉的是 K＝1.5、4 秒和 8 秒时的 LSTM。候选中表现最好的 MLP 平均 RMSE 分别高出 0.0067 和 0.0268 弧度，两项配对差异均未通过多重比较校正。候选范围会受超参数与训练预算影响，只能用作初筛。跨系统、等时间、近似等参数规模的复查见[计算预算对排名迁移的影响](compute-transfer.md)。

## 复现

先按[首页](../README.md)安装环境。用 PowerShell 进入含 `pyproject.toml` 的研究项目目录（GitHub 仓库中的 `research/`），从干净的输出目录运行。已存在的训练目录会触发自动时间戳保护，导出脚本按下面的目录名读取。原始权重和逐轨迹文件保存在本地的 `results/`，版本库内保留紧凑表格和图。以下计算规模较大，快速验证请先用首页的小规模命令。

```powershell
$xpu = ".\.venv-xpu\Scripts\python.exe"
$cpu = ".\.venv\Scripts\python.exe"
& $xpu standard_map_transformer.py --models all --k 0.2 1.5 5 --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --device xpu --epochs 16 --layers 1 --window 8 --hidden 64 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/main
& $cpu standard_map_transformer.py --models drift --k 0 0.2 1.5 5 --observation full angle last-angle --seeds 301 302 303 304 --trajectories 10 --test-trajectories 2048 --steps 58 --window 8 --horizon 50 --batch-size 2048 --threads 2 --device cpu --quiet --no-plots --output-dir results/controls
& $xpu standard_map_transformer.py --models all --k 1.5 --observation angle last-angle --seeds 101 102 103 104 105 106 --device xpu --epochs 16 --layers 1 --window 8 --hidden 64 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/observations
& $xpu standard_map_transformer.py --models mlp gru lstm ltc cfc mingru ssm kan transformer --k 1.5 --seeds 101 102 103 104 105 106 --device xpu --epochs 16 --layers 1 --window 8 --parameter-budget 19228 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/matched
& $xpu standard_map_transformer.py --models mlp transformer --k 0.2 5 --seeds 101 102 103 104 105 106 107 108 109 110 111 112 --device xpu --epochs 16 --layers 1 --window 8 --parameter-budget 19228 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/reversal
& $xpu standard_map_transformer.py --system harper --models linear mlp gru lstm ltc cfc mingru ssm kan transformer --k 1.5 --seeds 201 202 203 204 205 206 207 208 209 210 211 212 --device xpu --epochs 16 --layers 1 --window 8 --hidden 64 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/harper
& $xpu standard_map_transformer.py --system cat --models linear mlp gru lstm ltc cfc mingru ssm kan transformer --seeds 401 402 403 404 405 406 407 408 409 410 411 412 --device xpu --epochs 16 --layers 1 --window 8 --hidden 64 --trajectories 192 --test-trajectories 128 --steps 96 --horizon 50 --batch-size 512 --lr 0.002 --dropout 0.05 --quiet --save-models --output-dir results/cat
foreach ($k in @("0.2", "1.5", "5.0")) {
    $tag = $k.Replace(".", "")
    $folder = "results/main/k-$($k)-full"
    & $cpu -m standard_map.retest $folder --device cpu --offset 0 --output "results/audit/cpu-k$($tag)-replay.csv"
    & $cpu -m standard_map.retest $folder --device cpu --offset 10000 --test-trajectories 256 --output "results/audit/cpu-k$($tag)-fresh.csv"
}
& $xpu -m scripts.run_lorenz --device xpu --output-dir results/lorenz
& $cpu -m scripts.export_study
```

导出程序检查种子与模型覆盖、每条轨迹与每一步误差的汇总、验证集最佳轮次和各模型均值。继续运行[动力学实验](dynamics.md)可补全其余 K 和 500 步分析，运行[资源实验](resources.md)可复现成本与扩展性研究。
