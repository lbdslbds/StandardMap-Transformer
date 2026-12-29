# 从哪一步开始复核

[首页](../README.md) · [表格索引](results/README.md) · [实验方案与模型定义](methods.md)

**仅克隆 GitHub 仓库即可完成第一节。** 在仓库根目录先执行 `cd research`。如果使用独立研究源码包，请进入包含 `pyproject.toml` 的目录。下面的命令均在该目录执行。第二、三节还需要独立保存的训练输出，仓库不包含原始运行目录、训练日志和模型权重。也可以依照各实验的说明重新训练。

| 要检查的问题 | 所需材料 | 是否训练 |
| --- | --- | --- |
| 报告里的均值、名次、配对检验和置换检验能否从逐次成绩算出？ | 研究源码包，含公开表格与测站快照 | 否，只用 Python 3.13 或以上标准库 |
| 保存的模型在原初值和新初值上表现如何？ | 源码和主实验权重，或完整实验包 | 否，需要 PyTorch |
| 从原始日志开始，能否生成两份离线报告、图和表？ | 完整实验包，含项目依赖指定版本对应的记录 | 否，使用 CPU，含 480 份前瞻检验权重和单通道 LSTM 重放记录 |

配套的 `StandardMap-Transformer-research.zip` 包含源码、测站快照和研究报告，`StandardMap-Transformer-main-weights.zip` 仅补充主实验配置与权重。要从训练记录重建报告，可以单独解压 `StandardMap-Transformer-full.zip`，其中已包括前两包的全部内容。三个包采用同一个顶层目录名。不同版本请解压到不同目录。Python wheel 用于安装模型库和命令行工具，研究脚本、数据与报告随源码提供。

交付目录中的 `SHA256SUMS.txt` 列出三个压缩包和 wheel 的 SHA-256。可在该目录中用 PowerShell 核对下载或复制后文件的完整性。

```powershell
Get-Content -Encoding utf8 SHA256SUMS.txt | ForEach-Object {
    $expected, $name = $_ -split "  ", 2
    if ((Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash -ne $expected) {
        throw "文件不匹配 $name"
    }
    Write-Output "OK $name"
}
```

## 一、只复算统计

```sh
python -S -m scripts.verify_results
```

脚本核对各实验的逐种子均值和总体标准差、配对符号检验与 Holm 校正、按预算的配对覆盖、模型选择、误差换算、计时分组和两项主检验。每个主检验都重新枚举 362,880 个模型标签排列。还会从三份测站数据重算无训练对照、归一化和 84 个三候选组合的验证选择。脚本不依赖训练目录。

部分统计需要 NumPy 才能完整生成。例如标准库核验会从逐次结果重算各目标的相关和去掉第 9 组后的均值，并检查重抽样分位数的顺序和范围。要重做整组重抽样，请在已安装项目依赖的副本中运行 `python -m scripts.transfer_sensitivity`，方法见[预测成绩与速度的比较](transfer-sensitivity.md)。复算统计无法单独证明模型训练过程、测试集选取或现实数据来源没有偏差。

## 二、复测主实验的预测

主实验有三个 K，每个 K 有 12 个种子和 10 个可训练模型。另有两种无需训练的预测规则。使用 GitHub 源码时，将权重包中的 `results/main/` 放到 `research/results/main/`。使用独立源码包时，把主实验权重包和源码包解压到同一父目录，使 `results/main/` 与 `standard_map/` 共用项目根目录。完整实验包已经包含两者。按[安装说明](../README.md#快速开始)配置 CPU 环境后，执行以下命令。

```sh
python -m standard_map.retest results/main/k-0.2-full results/main/k-1.5-full results/main/k-5.0-full --device cpu --offset 0 --output results/replay_all.csv
```

核对 `results/replay_all.csv` 与[主实验逐种子成绩](results/seeds.csv)中相同 K、种子和模型的指标。原训练使用 XPU，CPU 上连续递推可能放大单步浮点差异。改变 `--offset` 可以重复使用原权重，换一组初值评估。

在 CPU 上用 4 个线程复测时，432 条记录的 11 项预测指标与完整包内 `results/audit/cpu-k*-replay.csv` 的非空分数逐项相同。相对原 XPU 结果，单步 MSE 的最大绝对差为 7.16 × 10⁻⁷ 以内，50 步 RMSE 为 0.0227 弧度以内，连续有效步数和全程达标比例全部相同。主实验使用四通道输入。另有[单通道 LSTM 推理核验](lstm-replay.md)，涉及配平复验中的四个外部任务。

## 三、从记录重建全部研究结果

在完整实验包里，用安装了项目依赖的 CPU 环境执行以下命令。输出目录需为新目录。

```sh
python -m scripts.rebuild --output-dir results/rebuilt
```

程序将所需训练记录、逐轮日志、测站快照和前瞻验证权重复制到临时目录。起始目录内没有任何已发表的表格。它会从逐轮验证损失检查计时实验的最佳轮次，从逐批记录重算硬件统计和 500 步结果，核对已有的测站候选名单，在 CPU 上重放前瞻模型并重新生成图表。全部统计通过核验后，才将文件复制到指定位置。可打开 `results/rebuilt/study.html` 和 `results/rebuilt/report.html`。若确实要更新项目中的导出文件，可改用 `python -m scripts.rebuild --publish`。

设备时间来自保存的实测记录。重建不会再次测时、下载数据、训练模型或更改冻结名单。不同版本或平台可能改变浮点规约、图片字体或换行。需要在另一设备上重新训练、计时或检验选型时，请按下列各项的复现命令另建结果目录。

复现测试使用 Windows、Python 3.15.3、CPU 版 PyTorch 2.16.0 和四个计算线程。两次从空目录开始，119 张 CSV 表、8 张 PNG 图、2 份 HTML 报告的内容逐字节相同。另在 Python 3.13.17、3.14.11 和 3.15.3 上运行了标准库核验。完整测试覆盖 Python 3.13 和 3.15 的 CPU 环境及 Python 3.15 的 Intel XPU 环境。尚未在 CUDA 和 Apple MPS 上验证。

## 正式训练如何计数

按每次从头初始化并完成的训练计数。预热、多个时限共用的同一训练、不同预测长度的评分、从已保存权重重放、解析和无训练对照均不重复计数。两次同机限时实验确实重新训练了模型，虽然复用了随机种子，不能把它们当作两批独立初值。

| 实验 | 训练次数 | 核对表格 |
| --- | ---: | --- |
| [主实验](benchmark.md#主实验) | 360 | [主实验](results/seeds.csv) |
| 观测遮蔽、参数配平、反转检验、Harper 和猫映射 | 462 | [辅助实验](results/auxiliary_seeds.csv) |
| Lorenz-63 | 120 | [逐次成绩](results/lorenz_seeds.csv) |
| [K 扫描](dynamics.md)，扣除复用主实验的三个 K | 540 | [各 K 记录](results/difficulty_seeds.csv) |
| [限时训练和复测](resources.md#训练时限与等轮数对照) | 480 + 480 | [首次](results/timed_seeds.csv) · [复测](results/repeat_timed_seeds.csv) |
| [模型和数据规模](resources.md#分开改变参数量数据量和训练轮数) | 684 | [逐检查点成绩](results/scaling_seeds.csv) |
| [窗口和学习率](preferences.md)，固定轮数 | 1,080 + 852 | [校准](results/preference_calibration.csv) · [测试](results/preference_test.csv) |
| [前瞻选型](validation.md) | 480 | [逐次成绩](results/prospective_seeds.csv) |
| [按时限调参](preferences.md#每个时限都单独调参) | 1,080 + 1,184 | [校准](results/timed_search_calibration.csv) · [测试](results/timed_search_test.csv) |
| [配平参数和时间的模拟复验](compute-transfer.md) | 1,080 | [各时限记录](results/compute_transfer_seeds.csv) |
| [真实测站](observed.md) | 360 | [各时限记录](results/observed_seeds.csv) |
| **合计** | **9,242** | [逐项去重逻辑](../scripts/verify_results.py) |

计时实验主要保存任务顺序、训练历史、各预算的验证选择和最终成绩。没有保存这些训练的全部检查点权重。因此可以从记录核对时间和选权逻辑，若要给这些模型更换测试集，需要按对应方案重新训练。
