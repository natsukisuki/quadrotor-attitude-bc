# 第六阶段补充实验 · 低学习率微调验收

2026-12-16 · [收敛与九模型状态表](PHASE6_EXTRA_CONVERGENCE.md) · [离线、闭环与计算成本](PHASE6_EXTRA_COMPARISON.md) · [项目计划](../../PROJECT_PLAN.md)

**P6E-01 至 P6E-06 实验流程通过。仅 1 个模型满足预设平台判据。** 九个模型分别从原第六阶段最佳权重开始，全部追加 600 个验证周期，共 928800 次更新。完成 1440 次独立闭环复测，1158448 个实跑控制周期。第七阶段未启动。第 211 轮 MLP 演示基准和前六阶段存档全部保留。

## 选择建议

保留本轮九份最佳模型用于研究和离线对照，暂不更换演示控制器。5、10、25 帧的离线动作 RMSE 平均分别下降 6.47、4.02、4.30 ΔPWM，三份种子模型的最大绝对误差反而增大。三个窗口在固定 30 条上的闭环 RMSE 平均降幅均不足 0.0014°，达标数不变。新 25 帧种子 16 在 G01 新增两次越界。放宽 5 秒的强扰动恢复数分别由 40、44、40 变成 40、44、39（各 48 次）。没有统一增加预算的控制性能依据。

## 验收证据

| 项目 | 结论 | 证据 |
|---|---|---|
| P6E-01 | 通过 | [原始权重检查](../../results/phase6_extra/inspect.log)、[初值复算](../../results/phase6_extra/initial.json)。训练、验证共 18 项与原记录精确一致。Adam 全部新建。 |
| P6E-02 | 通过 | [事前协议](../../results/phase6_extra/protocol.json)、[逐周期历史](../../results/phase6_extra/train/)、[八次降率](../../results/phase6_extra/stats/lr_changes.csv)及[百周期窗口](../../results/phase6_extra/stats/windows.csv)。 |
| P6E-03 | 通过 | [训练统计](../../results/phase6_extra/stats/training.csv)。10 帧 20261214 在第 600 周期满足平台条件，其余 8 个耗尽预算，无过拟合早停。 |
| P6E-04 | 通过 | [离线分组](../../results/phase6_extra/stats/offline_groups.csv)、[同种子配对](../../results/phase6_extra/stats/offline_deltas.csv)及[首帧和极值](../../results/phase6_extra/stats/initial.csv)。 |
| P6E-05 | 通过 | [逐个工况配对](../../results/phase6_extra/stats/case_pairs.csv)、[共同排除集合](../../results/phase6_extra/stats/excluded.json)、[组结果](../../results/phase6_extra/stats/closed_groups.csv)及[恢复诊断](../../results/phase6_extra/stats/pulse.csv)。 |
| P6E-06 | 通过 | [复核日志](../../results/phase6_extra/review_tests.log)，78 项测试通过，27 条警告来自原有依赖。已保存报告、图表和隔离复现入口。 |

![最终固定窗口对照](../../results/phase6_extra/figures/windows.png)

## 中断处理与保留范围

工作区基线 469f1d0，.venv，PyTorch 2.8.0+cpu，Ubuntu 20.04。2026-12-15 低电量暂停后，工作站重启，原进程和仅存于内存的微调中间状态已丢失。保留[中断批次日志](../../results/phase6_extra/interrupted_20261215/train/)及[供电记录](../../results/phase6_extra/power.log)。12 月 16 日从同一原始权重和已锁定规则重新执行，重叠区间逐轮训练与验证值一致。没有把上一次的更新重复计入。现有作业增加逐轮恢复点。微调和中断后恢复的区别见[收敛报告](PHASE6_EXTRA_CONVERGENCE.md)。

所有先前模型、数据和结果共 7704 个文件通过[前后哈希复核](../../results/phase6_extra/preservation.log)。原控制增益、环境、240 Hz、标签、历史定义和 160 条协议均保持不变。没有重新采集数据或提交 Git。

## 入口

- [训练程序](../../attitude_learning/finetune.py)、[批量训练脚本](../../scripts/finetune_phase6.sh)。
- [独立评估](../../attitude_learning/finetune_eval.py)、[配对统计](../../attitude_learning/finetune_stats.py)、[绘图](../../attitude_learning/finetune_plots.py)、[评估脚本](../../scripts/phase6_extra_evaluate.sh)。
- [测试](../../tests/test_finetune.py)、[独立目录复现脚本](../../scripts/recheck_phase6_extra.sh)。完整重跑需要原阶段权重、被忽略的 NPZ 和本机 CPU 编号。已有训练进程时不重复启动。

## 复现和数据入口

以项目根目录为工作目录，使用原 .venv 和旧权重、完整未裁剪的本地原始文件。独立复跑脚本新建临时目录，通过相对输入链接复用旧档案，需要保留被 Git 忽略的原始 NPZ。本机 20 个逻辑 CPU，脚本使用 taskset 绑核。不同拓扑机器需要相应调整核编号。快速复查已实际通过。完整复跑脚本未额外跑第二遍全部训练。

```bash
# 隔离验证 9 个模型的协议、原训练及验证损失、旧轨迹
bash scripts/recheck_phase6_extra.sh --probe
# 在空白临时目录完整微调和复测
bash scripts/recheck_phase6_extra.sh
# 原目录仅复核已保存成果
.venv/bin/python -m pytest -q tests
sha256sum -c results/phase6_extra/before.sha256
```

原作业执行环境与核心命令如下。已有存档请用上一段的隔离脚本。实际训练前先运行了 preflight、归档检查和规则测试，训练器会检查协议哈希及当前权重。正式完成批次沿用同一锁定文件。已冻结最佳权重的前 8 个模型以 3 个并发进程调用 finetune_eval.launch，最后一个作业结束后评估脚本补齐未完成模型。所有阈值均在查看本轮测试结果前确定。串行计时在训练和仿真进程结束后进行。

```bash
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python -u -m attitude_learning.finetune preflight
.venv/bin/python -u -m attitude_learning.finetune_eval --verify
bash scripts/finetune_phase6.sh
bash scripts/phase6_extra_evaluate.sh
```

[训练日志](../../results/phase6_extra/train/) · [每个检查点与配置](../../checkpoints/phase6_extra/) · [离线预测](../../results/phase6_extra/offline/) · [闭环 NPZ 与清单](../../results/phase6_extra/runs/) · [逐次评分与审计](../../results/phase6_extra/scored/) · [统计表](../../results/phase6_extra/stats/) · [16 张图](../../results/phase6_extra/figures/)

每个控制器目录内 runs.jsonl 记录工况代码、实际步数、终止标记、动力学与 SHA-256。原始文件中保留动作前后状态、真实和指定测量输入、限幅前后动作、PWM、RPM、计时和异常事件。stats/cases.csv 含 31 个控制器 × 176 行，其中每个控制器的 16 行为同一放宽轨迹的 2 秒截面。[失败表](../../results/phase6_extra/stats/failures.csv)需按 stage、suite、code、horizon 区分，不能将全部行数作为独立实验总数。原始第六阶段控制器得分在新共同集合上重新聚合，不改写原 CSV。带 _groups 的统计表给出均值和样本标准差，带 _deltas 的表列出同种子差，符号为微调后减原模型。

新增实现位于 attitude_learning/finetune*.py。lstm_run.py 增加独立输出目录参数，lstm_score.py 增加可选的新模型、原始轨迹和评分目标路径，原调用默认行为不变。tests/test_finetune.py 对锁定规则、实际学习率、恢复点、原始输入、一致性和统计分母做独立复核。.gitignore 仅新增本轮运行轨迹 NPZ 的忽略路径。原始数据都保留于本地，单独 Git 检出不含全部原始文件。

诊断记录中保留早期测试与启动错误。停止规则测试初稿的一段构造数据实际满足平台规则，修正了测试数据，未修改正式判据。隔离脚本最初先读未生成的协议，已调整执行顺序。[隔离核验](../../results/phase6_extra/probe_final.log)通过。首批并行评估的临时启动命令引用了不存在的变量，在启动仿真前退出，修正为显式输出路径后正常执行。正式结果由逐模型文件、[已完成作业](../../results/phase6_extra/ready.log)和[最终检查](../../results/phase6_extra/simulation.log)核实。并发的个别控制台完成提示交错，以各自独立日志为准。
