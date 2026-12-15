# 第五阶段验收 · 消融实验与泛化研究

2026-12-14 · [总计划](../../PROJECT_PLAN.md) · [数据量和历史消融](PHASE5_ABLATION.md) · [泛化与鲁棒性](PHASE5_GENERALIZATION.md)

**P5-01 至 P5-08 实验流程通过，控制性能存在明确边界。** 新训练 20 个 MLP，复用第三阶段第 211 轮权重作为 D100 的首种子，H1 与 D100 共用。21 个 MLP 加原始 PID，各独立执行 72 条，共 1,584 次仿真、1,205,480 个实际控制周期。保留 288 条未达标记录，其中 44 条提前终止。未用测试结果反向选模。仍限定于 CF2X 软件仿真。

## 1. 实验结论

| 研究问题 | 观察和判断 |
|---|---|
| 数据量 | D25、D50、D100 的离线 RMSE 分别为 184.66、145.85、119.78 ΔPWM。闭环跟踪 RMSE 为 4.6298°、4.6238°、4.6244°。增加数据对模仿精度有明确帮助，跟踪误差未单调下降。 |
| 连续历史 | 连续 5 帧 H5-S1 离线 RMSE 为 85.01 ± 0.50 ΔPWM，较 D100 降低约 29%。闭环仅由 4.6244 ± 0.0033° 变为 4.6211 ± 0.0040°，种子波动不可忽略。 |
| 历史跨度 | 固定 7299 参数，16.67 ms 的连续 5 帧离线拟合优于 83.33 和 166.67 ms 两组。后两组分别为 106.17 和 105.65 ΔPWM，证据不足以区分优劣。重复当前帧为 119.28 ΔPWM，与单帧接近。 |
| 控制边界 | PID 和所有 MLP 固定基准均通过 29/30，额外水平保持全部通过。38 个独立条件上每个 MLP 通过 26 条，PID 通过 24 条。两个差异均来自最高噪声组，不足以证明普遍优于 PID。 |
| 离线与闭环 | H5-S1 离线最好，但 0.90 mN·m 外力矩下 RMSE 为 2.270 ± 0.300°，高于 D100 的 1.468 ± 0.007°。更低离线误差没有保证更好的扰动响应。 |

![各组新工况通过率](../../results/phase5/figures/general.png)

## 2. 流程验收

| 编号 | 结果 | 证据 |
|---|---|---|
| P5-01 | 通过 | [分层与训练范围](../../results/phase5/ranges.log)。60/120/240 条严格嵌套，每类 12/24/48 条。每组独立拟合归一化。 |
| P5-02 | 通过 | [接口测试](../../results/phase5/probe.log)与[全量复核](../../results/phase5/audit.log)。按每条实时反馈独立重建窗口，批推理与逐帧指令最大绝对差 0.01828 ΔPWM。 |
| P5-03 | 通过 | [训练设置](../../results/phase5/training.json)、[逐种子表](../../results/phase5/stats/training.csv)、[组间均值与样本标准差](../../results/phase5/stats/training_groups.csv)。每组 3 个种子，PID 单参考。 |
| P5-04 | 通过 | [同分布与各类工况](../../results/phase5/stats/scores_groups.csv)、[分段指标](../../results/phase5/stats/response_groups.csv)。原始 MLP、PID 的 31 对轨迹与第四阶段保留数组逐值一致，计时除外。 |
| P5-05 | 通过 | [事先锁定的矩阵](../../results/phase5/protocol.json)、[各等级](../../results/phase5/stats/levels_groups.csv)、[失败清单](../../results/phase5/stats/failures.csv)。单独统计 3 个标称对照和 38 个独立新工况，未发现测试数据泄漏。 |
| P5-06 | 通过 | [消融分析](PHASE5_ABLATION.md)、[泛化分析](PHASE5_GENERALIZATION.md)、[逐模型关系表](../../results/phase5/stats/relationship.csv)。报告首帧、方差、未达标和提前终止。 |
| P5-07 | 通过 | [11 张图](../../results/phase5/figures/)、[原始仿真与离线数据](../../results/phase5/runs/)、[训练记录](../../results/phase5/train/)、[测试](../../results/phase5/tests.log)及下方命令。 |
| P5-08 | 通过 | 本目录三份文档、docs 根目录相对链接、PROJECT_PLAN.md 已同步。 |

## 3. 文件与执行记录

- 代码基线 446928a，Ubuntu 20.04.6，Python 3.11.16，PyTorch 2.8.0+cpu，PyBullet 3.2.7，gym-pybullet-drones 2.1.0（e712698）。未升级依赖或修改官方源码。
- 扩展 [mlp_data.py](../../attitude_learning/mlp_data.py)、[train.py](../../attitude_learning/train.py) 和 [flight.py](../../attitude_learning/flight.py)，保留默认调用路径。新增 [训练调度](../../attitude_learning/ablation.py)、[历史与扰动](../../attitude_learning/phase5_scenarios.py)、[协议](../../attitude_learning/phase5_protocol.py)、[运行器](../../attitude_learning/phase5_run.py)、[统计](../../attitude_learning/phase5_stats.py)、[串行计时](../../attitude_learning/phase5_timing.py)、[绘图](../../attitude_learning/phase5_plots.py)、[核验](../../attitude_learning/phase5_audit.py)和 [tests/test_phase5.py](../../tests/test_phase5.py)。复用第四阶段控制器、评分与阈值。
- [20 份新检查点](../../checkpoints/phase5/)按组名和种子分目录，内含 best.pt 与 config.json。原始 [D100 第一个种子](../../checkpoints/phase3/best.pt) 和[训练记录](../../results/phase3/train/)保持原路径。启动及完成时刻见 [train.log](../../results/phase5/train.log)，12:10:48 至 12:17:25，共 397 秒。并行训练最多 8 个单线程作业，20 个训练循环计时相加为 2701.65 秒，含数据校验和保存的单作业计时合计 2771.39 秒。计时相互重叠，不能把合计当墙钟时长。
- 每个 runs/控制器/ 下保存 meta.json、manifest.jsonl、各轨迹 ID.npz、episodes.csv、segments.csv、failures.json。MLP 另含 offline.npz。清单记录实际步数、异常、惯量回读和哈希，原始数组含动作前后状态、目标、限幅前后命令、PWM、RPM、终止标记及计时。stats 下同名带 _groups 的表给出种子平均值与样本标准差。每组均值对应三份独立训练，固定情景仍共享。
- 原始数组占据大部分存储。为遵守项目不提交大数据的约定，.gitignore 只新增 /results/phase5/runs/*/*.npz。保留全部本地文件，单独复制或归档项目时应包含这些文件和第二阶段原始轨迹。未暂存或提交 Git。
- 39 项测试通过。15 条警告来自上游 pkg_resources 弃用与 Gymnasium Box 边界精度转换。初次汇总遇到常数列的相关系数警告，已明确标记无定义并对比重算表。并发控制台个别完成提示同一行交错，以每个模型独立日志和 manifest 为准。

## 4. 复现顺序

从项目根目录执行。下列命令将结果写到新临时目录，原项目只有模块和冻结输入被引用。确保保留原有 .venv、阶段二正式 NPZ 及阶段三、四的存档。脚本要求输出文件不存在。全量运行有约 600 MB 结果，另需运行时资源。

```bash
set -eo pipefail
unset PYTHONPATH PYTHONHOME
src="$PWD"
out=$(mktemp -d)
echo "$out"
mkdir -p "$out/results/phase5" "$out/checkpoints/phase5"
ln -s "$src"/{.venv,attitude_learning,datasets,gym-pybullet-drones} "$out/"
ln -s "$src"/results/{phase3,phase4} "$out/results/"
ln -s "$src/checkpoints/phase3" "$out/checkpoints/"
cd "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$out/.cache/matplotlib"
.venv/bin/python -m pytest -q -s "$src/tests/test_phase5.py"
.venv/bin/python -u -m attitude_learning.ablation --workers 8 > results/phase5/train.log 2>&1
.venv/bin/python -m attitude_learning.phase5_protocol
.venv/bin/python -u -m attitude_learning.phase5_run --workers 5
.venv/bin/python -m attitude_learning.phase5_stats
.venv/bin/python -m attitude_learning.phase5_timing
.venv/bin/python -m attitude_learning.phase5_plots
.venv/bin/python -m attitude_learning.phase5_audit
```

实际运行在项目根目录，训练启动后并行验证接口并锁定矩阵，再对已经选定最佳权重的模型分批执行 `python -u -m attitude_learning.phase5_run --ready --workers 3`，后续批次使用 `--ready --workers 5`。前台示例等待所有训练结束后一次评估，实验条件相同，墙钟时间不同。另在上述临时目录结构下重建了相同哈希的矩阵，复跑原始 D100 的 72 条轨迹和离线评估，除计时外全部数组逐值一致。启动器只跳过已完成作业。对已有存档复核时，在原项目根目录用相同的环境变量，解释器始终使用项目 .venv。

```bash
sha256sum -c results/phase5/original.sha256
.venv/bin/python -m pytest -q tests
.venv/bin/python -m attitude_learning.phase5_audit
.venv/bin/python -m attitude_learning.phase5_stats --output "$(mktemp -d)/stats"
```

## 5. 第六阶段建议，尚未执行

建议起点为输入 9 维、单层 32 隐藏单元的轻量 LSTM，最后时刻隐藏态接 Linear(32,3)，合计 5603 参数。先用长度 5、stride=1 的 16.67 ms 窗口，每个窗口从零隐状态开始，与 H5-S1 同样的首帧填充及监督时刻。再按预算考察连续更长窗口。若改为跨窗口维持隐状态，应另列协议并严格按轨迹重置。保持相同训练种子与预算，将离线误差、扰动后恢复和推理时间并列。第五阶段已分析的条件仅适合复测，新增未知泛化评价需要另行留出工况。第七阶段报告和答辩任务保留。
