# 如何复核研究数据

[返回项目首页](../../README.md) · [综合对比](study.html) · [逐步曲线](report.html) · [复核统计、重放权重与重建全部图表](../reproduce.md)

下载项目后直接打开两个 HTML 文件即可。图表数据已经嵌在文件里。若要使用表格下载链接，请保持整个目录的位置关系。在项目根目录运行 `python -m scripts.verify_results`，可以仅用 Python 标准库从逐种子表格独立复算关键数字。

| 问题 | 汇总 | 对应的观测或检查 |
| --- | --- | --- |
| [默认设置的表现](../benchmark.md) | [主表](benchmark.csv) | [种子](seeds.csv) · [两两比较](pairwise.csv) · [对 Transformer](paired.csv) · [新初值](retest.csv) |
| 观测和参数量 | [遮蔽](observations.csv) · [配平](matched.csv) · [名次变化](reversal.csv) | [辅助实验种子](auxiliary_seeds.csv) · [解析校准](controls.csv) |
| [跨系统验证](../benchmark.md#在其他系统上检验排序) | [排名相关](transfer.csv) · [三候选筛选](screening.csv) | [名次](transfer_ranks.csv) · [Lorenz-63](lorenz_seeds.csv) |
| [前瞻选型](../validation.md) | [五种策略](prospective_policies.csv) · [十个模型](prospective_models.csv) · [相关与覆盖](prospective_screening.csv) | [逐次训练](prospective_seeds.csv) · [先冻结的选择](prospective_plans.csv) · [逐策略成本和误差](prospective_decisions.csv) · [配对检验](prospective_paired.csv) · [归一化](prospective_normalization.csv) |
| [新系统的补充分析](../validation.md) | [按指标对比名次](prospective_transfer.csv) · [分段误差与轨迹离散度](transfer_paths.csv) | [各模型名次](prospective_transfer_ranks.csv) · [重放明细](transfer_paths_seeds.csv) |
| [跨系统算力对照](../compute-transfer.md) | [成绩和成本](compute_transfer.csv) · [相关系数](compute_transfer_correlations.csv) · [置换检验](compute_transfer_test.csv) | [逐次训练](compute_transfer_seeds.csv) · [完成覆盖](compute_transfer_coverage.csv) · [名次与速度对照](compute_transfer_ranks.csv) |
| [真实观测](../observed.md) | [误差与计算成本](observed.csv) · [简单对照](observed_controls.csv) · [相关](observed_correlations.csv) · [置换检验](observed_test.csv) | [数据与时间划分](../../data/observed/README.md) · [逐次训练](observed_seeds.csv) · [覆盖](observed_coverage.csv) · [逐架构名次](observed_ranks.csv) |
| [真实任务初筛](../observed-protocol.md) | [固定的源排名和候选](observed_source.csv) · [策略比较](observed_policies.csv) | [逐种子决策和评分](observed_choices.csv) |
| [单通道 LSTM 的 XPU 数值复核](../lstm-replay.md) | [Mackey–Glass 的 36 个预算检查点](compute_transfer_lstm_replay.csv) | [三个测站的 108 个预算检查点](observed_lstm_replay.csv) |
| [测量时段对排名的影响](../observed.md#训练快慢对排名迁移的影响) | [分时段相关](runtime_correlations.csv) | [每组耗时和轮数](runtime_repeats.csv) |
| [预测成绩与速度的比较](../transfer-sensitivity.md) | [两种相关之差、整组重抽样与排除中断组的结果](transfer_sensitivity.csv) | [模拟任务明细](compute_transfer_seeds.csv) · [测站明细](observed_seeds.csv) |
| [K 与敏感性](../dynamics.md) | [难度](difficulty.csv) · [真实轨迹 FTLE](difficulty_ftle.csv) | [种子](difficulty_seeds.csv) · [组内敏感性](sensitivity_octiles.csv) · [初值扰动](perturbation.csv) |
| 长期滚动 | [分段误差](long_errors.csv) · [达标情况](long_survival.csv) | [逐种子误差](long_error_seeds.csv) · [逐种子达标情况](long_survival_seeds.csv) |
| 已知方程形式后拟合 K | [四种精度条件](structure.csv) | [每个种子的估计和成绩](structure_seeds.csv) |
| [硬件成本](../resources.md) | [首次](profiles.csv) · [复测](repeat_profiles.csv) | [首次逐轮](profile_trials.csv) · [复测逐轮](repeat_profile_trials.csv) |
| 递归预测整段耗时 | [CPU 与 XPU](rollout_cost.csv) | [逐轮延迟及吞吐](rollout_cost_trials.csv) |
| 同权重跨设备预测 | [误差、有效步数与延迟](rollout_quality.csv) | [逐轮预测差异](rollout_quality_seeds.csv) |
| 限时和等轮数 | [首次](timed.csv) · [复测](repeat_timed.csv) · [两轮对齐](timed_replication.csv) | [首次明细](timed_seeds.csv) · [复测明细](repeat_timed_seeds.csv) · [覆盖](timed_coverage.csv) · [复测覆盖](repeat_timed_coverage.csv) |
| 规模、数据与更新 | [全部档位](scaling.csv) · [配对变化](scaling_effects.csv) · [500 步](scale_long.csv) | [每个检查点](scaling_seeds.csv) · [新初值的 500 步](scale_long_seeds.csv) |
| 为每种架构选择配置 | [不设上限](selected.csv) · [前向乘加上限](capped.csv) · [实测时间上限](time_selected.csv) | [不设上限](selected_seeds.csv) · [乘加上限](capped_seeds.csv) · [限时全部尝试](time_attempts.csv) |
| 一并计算搜索成本 | [给定总预算的误差和耗时](search.csv) | [每折五个种子的搜索与最后一次训练](search_seeds.csv) |
| [训练一次再反复预测的成本](../deployment.md) | [成本与达标次数](deployment.csv) · [配置建议](deployment_plans.csv) | [逐折决策和测试](deployment_seeds.csv) · [三轮计时的选择](deployment_latency.csv) |
| [窗口与学习率](../preferences.md) | [验证网格](preference_grid.csv) · [独立测试](preferences.csv) | [选型种子](preference_calibration.csv) · [确定的配置](preference_plan.csv) · [测试种子](preference_test.csv) · [配对比较](preference_paired.csv) |
| [逐时限调参](../preferences.md#每个时限都单独调参) | [独立测试](timed_search.csv) · [配置](timed_search_plan.csv) · [覆盖](timed_search_coverage.csv) | [校准记录](timed_search_calibration.csv) · [测试记录](timed_search_test.csv) · [相对默认](timed_search_paired.csv) · [架构对比](timed_search_pairwise.csv) |
| [校准种子敏感性](../preferences.md#选中的设置有多稳定) | [再次选中同一配置的次数](preference_stability.csv) | [逐一去掉校准种子的结果](preference_omissions.csv) |
| [训练进程重启前后的敏感性](../preferences.md#重启前后的敏感性检查) | [排除跨重启种子后的结果](timed_search_recovery.csv) | [全部尝试和时间记录](timed_search_test.csv) |

## 表格约定

- `seed` 是训练重复编号。相同实验条件下按相同种子配对。窗口、预测步、同一训练路径上的多个检查点，以及同一组种子的再次计时，都不能增加独立训练种子数。
- `runs` 是当前汇总实际包含的种子数。`_mean` 和 `_std` 分别是跨种子均值和总体标准差。时间约束下出现空格表示不适用或缺少完整观察，不能当成零。训练时限表只汇总该档全部模型均有结果的种子。
- `one_step_mse` 使用真实历史。`rollout_rmse` 使用整个递归预测前缀，`block_rmse` 只使用指定区间。`valid_steps` 是首次超阈值前的连续步数，`valid_through_horizon` 为全程达标比例，范围 0 到 1。两个周期坐标使用最短圆弧误差。Lorenz-63 和前瞻检验的三个非周期系统分别用训练集标准差归一化。
- 在规模表中，`budget` 为目标参数量，0 表示固定容量线性模型。实际参数见 `parameters`。`factor` 为训练轨迹数的倍数，`epochs` 为训练轮数上限，`updates` 为优化器更新次数。`best_epoch` 为这段预算内基于验证损失选中的轮次。
- 在限时表中，`budget` 用 s 或 ep 标记秒数或轮数。`elapsed` 是上限内最后完成的轮次时间。`projection_macs` 为单条前向主要算子乘加数，`train_forward_gmacs` 为累计训练前向乘加量，单位十亿次。训练时间以秒计，单次调用延迟以毫秒计，张量峰值内存以 MiB 计。
- 在测站表中，`one_step_rmse_native` 和 `rollout_rmse_native` 还原到 °C、ft³/s 或 m。原单位误差逐次换算后再平均。三个测站使用不同物理量，请在同一测站内比较。标准化分数、原单位误差和架构名次回答不同的问题。
- 在排名表中，`spearman` 比较源和目标的预测名次，`speed_spearman` 只用源训练速度预测目标名次。`p_two_sided` 检验架构标签随机排列时是否容易得到同样大的绝对平均相关。两种排名的差值另见[按测量组重抽样](../transfer-sensitivity.md)。
- `rmse_delta` 为模型减参照的配对平均误差差值。负值表示该模型 RMSE 较低。`p_sign` 为双侧符号检验，`p_holm` 为同组比较经 Holm 校正后的 p 值。不同实验的校正范围请查相应研究页面。
