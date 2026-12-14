# 第四阶段验收 · MLP 闭环仿真与 PID 对比

2026-12-14 · [方法、逐项分析与复现命令](PHASE4_CLOSED_LOOP.md) · [项目计划](../../PROJECT_PLAN.md) · [原始结果](../../results/phase4/)

**实验流程 P4-01 至 P4-08 均通过，控制性能部分通过。** 冻结的 MLP 在 CF2X 软件仿真中独立闭环，完成全部 30 条同分布留出轨迹和额外 4 秒水平保持。PID 与 MLP 各通过 29/30 条，水平保持另计，均通过。两者在正弦轨迹 168 上均未达到预定的连续跟踪标准。没有接触、越界、非有限值或提前终止。

## 1. 主结果

每个控制器使用相同 30 个初值和指令序列，分别从静止启动，独立步进 21,960 次，共 91.5 秒仿真时间。每帧按实际姿态减当期参考计算误差，角度单位为度。以下汇总包括未达标的 168，排除单独的水平保持、试运行、GUI 和复跑。综合 RMSE 按全部帧和三个分量合并计算。

| 指标 | PID | MLP |
|---|---:|---:|
| Roll / Pitch / Yaw RMSE (°) | 3.3912 / 3.5983 / 6.2690 | 3.3986 / 3.6057 / 6.2853 |
| Roll / Pitch / Yaw MAE (°) | 2.0008 / 2.1960 / 3.4591 | 2.0067 / 2.2023 / 3.4695 |
| 三轴合并 RMSE / MAE (°) | 4.6097 / 2.5520 | 4.6208 / 2.5595 |
| 最大绝对误差 (°) | 43.7381 | 43.6980 |
| 任一轴限幅帧占比 | 4.294% | 2.719% |
| 电机 PWM / 环境 RPM 裁剪率 | 0 / 0 | 0 / 0 |
| 最大水平位移 (m) | 5.680 | 5.637 |
| 步后高度范围 (m) | 2.0000–2.0351 | 1.9998–2.0341 |

| 工况 | PID RMSE (°) | MLP RMSE (°) | PID 通过 | MLP 通过 |
|---|---:|---:|---:|---:|
| 初始姿态镇定 | 4.5782 | 4.5976 | 6/6 | 6/6 |
| 单轴阶跃 | 3.7091 | 3.7105 | 6/6 | 6/6 |
| 多轴阶跃 | 6.7480 | 6.7712 | 6/6 | 6/6 |
| 三轴正弦 | 4.1453 | 4.1484 | 5/6 | 5/6 |
| 随机多轴组合 | 3.5792 | 3.5885 | 6/6 | 6/6 |
| 水平保持，额外 4 秒 | 0 | 0.00209 | 1/1 | 1/1 |

镇定成功率均为 100%，其余四类跟踪合计均为 23/24（95.83%）。阶跃按每段末 0.2 秒是否始终保持在 ±1° 内验收，允许切换时产生较大瞬态误差。正弦和随机指令按每条完整轨迹合并 RMSE ≤5° 验收。5° 是本阶段事先选定的比较标准，未作为课程硬性指标。两者的动作和响应并不相同，30 对中有 27 对 MLP 跟踪 RMSE 略高。样本不足以认定两者等效。

![分工况姿态 RMSE](../../results/phase4/figures/groups.png)

## 2. 需要关注的现象

- **接近水平时有微小偏置。** MLP 从全零输入输出非零动作，最后一秒的 Roll、Pitch、Yaw 平均值为 +0.002509°、−0.001593°、+0.002228°，各轴峰峰值均小于 0.00000002°。4 秒内未观察到明显持续振荡。该实验无位置外环。
- **大初始偏差可以恢复。** 轨迹 80 的初始 Yaw 为 +30.655°。PID 和 MLP 三轴同时进入并保持在 ±1° 所需时间分别为 0.4417、0.4375 秒。多轴阶跃过渡期两条响应有差异，未观察到逐段放大。
- **轨迹 194 的反号在闭环复现。** 首帧 Pitch 指令分别为 −1883.02 和 +1114.32 ΔPWM。两条 Pitch 响应相差最多 0.177°，到 0.2 秒已缩小至 0.042°。MLP 自行完成全程，无 PID 接管。
- **轨迹 168 未达标。** PID 为 5.2531°，MLP 为 5.2570°。两者均有较明显的 Roll、Yaw 相位滞后，均跑满 4 秒。不能仅凭该案例把失败归因于神经网络。
- **计时**　22,920 次 MLP 单帧推理含输入标准化及输出反标准化，平均 42.66 µs。包含特征拼接、限幅、推力和混控的控制计算平均 55.42 µs，最大 489.50 µs，低于 4,166.67 µs 周期。未计入物理步进、日志、GUI 和其他系统负载，不保证硬实时。

![轨迹 168，两种控制器均未满足连续跟踪标准](../../results/phase4/figures/failure.png)

## 3. 流程验收

| 编号 | 状态 | 实际证据 |
|---|---|---|
| P4-01 | 通过 | [冻结参数与配置](../../results/phase4/formal/config.json)、[反馈核验](../../results/phase4/feedback.log)。按动作前实时状态复算网络，核对连续状态和实际 RPM。 |
| P4-02 | 通过 | [控制器](../../attitude_learning/closed_loop.py)复用 Predictor.raw、common_pwm 和 mix。将专家 act 和两处官方控制入口改为触发即报错的独立测试仍可步进。 |
| P4-03 | 通过 | [六项 DIRECT 试验](../../results/phase4/smoke.log)和[接口核验](../../results/phase4/smoke_check.log)，共 2,160 帧。 |
| P4-04 | 通过 | [正式运行清单](../../results/phase4/formal/runs.jsonl)包括 31 对、62 次真实仿真，共 45,840 步。重新执行的 30 条 PID 所有阶段二字段与原数据逐值相等。 |
| P4-05 | 通过 | [逐轨迹](../../results/phase4/metrics/episodes.csv)、[分段](../../results/phase4/metrics/segments.csv)、[分类聚合](../../results/phase4/metrics/summary.csv)、[失败记录](../../results/phase4/metrics/failures.json)。短记录判失败有独立测试。 |
| P4-06 | 通过 | [轨迹 194 逐帧表](../../results/phase4/metrics/case194.csv)、[离线与闭环配对](../../results/phase4/metrics/paired.csv)、[定量分析](../../results/phase4/metrics/analysis.json)、[训练集覆盖](../../results/phase4/coverage.log)。 |
| P4-07 | 通过 | [13 张图](../../results/phase4/figures/)、[PID GUI](../../results/phase4/gui_pid.log)、[MLP GUI](../../results/phase4/gui_mlp.log)及 [PID 窗口](../../results/phase4/gui_pid-window.log)、[MLP 窗口](../../results/phase4/gui_mlp-window.log)。 |
| P4-08 | 通过 | [复现说明](PHASE4_CLOSED_LOOP.md)、[全套测试](../../results/phase4/tests.log)、[62 次独立复跑](../../results/phase4/recheck.log)。除计时外，所有样本数组和指标一致。 |

## 4. 交付与边界

新增 attitude_learning/ 下的 closed_loop.py、closed_metrics.py、closed_analysis.py、closed_coverage.py、closed_plots.py，以及 tests/test_phase4.py、scripts/phase4_gui.sh、scripts/recheck_phase4.sh。更新 [flight.py](../../attitude_learning/flight.py) 和 PROJECT_PLAN.md。实验文件集中于 results/phase4/，两份文档位于 docs/phase4/，docs/ 根目录保留相对链接。

基线为 5665bea。保留原始轨迹、权重、仿真器和前三阶段结果，未训练或新增训练数据。flight.py 为共享循环增加可选控制器入口和 RPM 有限性保护，原有默认 PID 路径保留。其源码哈希发生变化，第二阶段旧批次的续采保护会拒绝用新版脚本续写。已完成的数据集不需要续采，加载、重放和审计通过，未改写原始哈希。

**第五阶段建议**　固定本轮阈值、频率和评估代码，在训练集内比较嵌套数据量与不同历史窗口，记录参数量并使用多种训练种子。将同分布复测与独立范围外工况分表，重点复核大误差、快速正弦和稳态残差。轨迹 168 与 194 已被分析，不应再充当未知泛化测试。未启动第五阶段。
