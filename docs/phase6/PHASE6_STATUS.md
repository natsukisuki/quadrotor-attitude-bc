# 第六阶段验收 · 固定窗口 LSTM 与 MLP

2026-12-15 · [训练及离线结果](PHASE6_LSTM_TRAINING.md) · [闭环、鲁棒性与时延](PHASE6_COMPARISON.md) · [项目计划](../../PROJECT_PLAN.md)

**P6-01 至 P6-08 流程验收通过，困难工况控制性能部分通过。** 9 个 LSTM 全部从头训练，完成 63 次基础试运行、1,440 次独立正式仿真和 1 次 LSTM GUI 演示。正式运行累计 1,159,603 个控制周期。另复核冻结 PID 和 12 份 MLP 的 2,080 条已有闭环记录。所有实验均为软件仿真。本次没有重新训练 MLP、修改既有权重或重新采集训练数据。

## 1. 结论与选择

| 研究问题 | 结果 |
|---|---|
| 模仿精度 | 相同五帧预处理，H5-S1-600 为 75.54 ± 1.93 ΔPWM，LSTM-5 为 57.55 ± 2.36，降幅 23.8%。 |
| 历史长度 | 5、10、25 帧的测试动作 RMSE 均值依次为 57.55、54.10、42.13。25 帧整体拟合最好，极端误差和恢复能力仍有短板。 |
| 闭环收益 | PID 为 4.6097°，D100-600 为 4.6240°，H5-S1-600 为 4.6215°，三个 LSTM 为 4.6175°、4.6178°、4.6152°。所有控制器都通过固定测试 29/30 与额外水平保持。 |
| 困难工况 | 原 38 条上所有学习模型均为 26/38，PID 为 24/38。LSTM-25 的一个种子完整运行数从常见的 36 降至 34。大阶跃、强脉冲和高频跟踪未全面改善。 |
| 成本 | 串行完整控制计算均值约 110–131 µs，高于 H5-S1-600 的 47 µs。串行无超周期，全部实跑有 172 次超周期，不保证硬实时。 |

**不建议用 LSTM 统一替换冻结基准。** 保留第三阶段第 211 轮模型作为原定 MLP 演示。LSTM-5 用于同历史条件的结构对照，LSTM-25 用于展示离线精度与困难工况完成率之间的差异。若强调噪声下动作平滑性，LSTM 有进一步研究价值。若强调强扰动恢复、演示稳定性与开销，单帧 D100 在这组试验上更合适。种子数仅三次，统计差异不代表普适优劣。

![窗口长度与控制表现](../../results/phase6/figures/windows.png)

## 2. 逐项验收

| 项目 | 结果 | 证据 |
|---|---|---|
| P6-01 | 通过 | [模型](../../attitude_learning/lstm.py)，单向单层 9→32→3，5603 参数，输出 (B,3)。 |
| P6-02 | 通过 | [窗口测试](../../tests/test_phase6.py)核验显式零初值、重复调用独立性、首帧填充、跨轨迹清空、屏蔽未来信息。[结果核验](../../tests/test_phase6_results.py)直接用原始训练文件复算全部位置统计量。 |
| P6-03 | 通过 | [9 个权重与配置](../../checkpoints/phase6/)、[逐周期训练日志](../../results/phase6/train/)、[限幅前后预测](../../results/phase6/offline/)。 |
| P6-04 | 通过 | [逐模型预算](../../results/phase6/stats/training.csv)、[离线分组](../../results/phase6/stats/offline_groups.csv)、[相同种子配对差](../../results/phase6/stats/paired.csv)。 |
| P6-05 | 通过 | [试运行](../../results/phase6/smoke5.log)、[正式数据](../../results/phase6/runs/)、[同分布统计](../../results/phase6/stats/closed_groups.csv)。试运行禁用官方控制计算入口，逐帧复算所有试运行命令和混控结果。 |
| P6-06 | 通过 | 复用[事前锁定的 160 条协议](../../results/phase6/protocol.json)，包括 38 条与全部诊断。[恢复](../../results/phase6/stats/pulse.csv)和[失败记录](../../results/phase6/stats/failures.csv)单独保留。 |
| P6-07 | 通过 | [串行](../../results/phase6/stats/serial.csv)、[实跑](../../results/phase6/stats/live.csv)、[15 张图](../../results/phase6/figures/)、[GUI 日志](../../results/phase6/gui.log)和 [X11 窗口记录](../../results/phase6/gui-window.log)。 |
| P6-08 | 通过 | 三份阶段文档、原始记录、[测试日志](../../results/phase6/tests.log)、[复现脚本](../../scripts/recheck_phase6.sh)、项目计划和追加的项目总档案。 |

工作区基线 a125146。既有 PROJECT_SUMMARY.md 是未跟踪文件，保留原文，仅追加新章节。旧权重、数据和结果 5,940 个文件全部通过[哈希复核](../../results/phase6/preserved.log)。未提交 Git。环境与原始基准核验见[environment.log](../../results/phase6/environment.log)。PyTorch 2.8.0+cpu，Python 3.11.16，未升级依赖。63 项测试通过，27 条警告来自上游 pkg_resources 弃用及 Gymnasium Box 精度转换。

## 3. 交付和验证细节

- 新增 [模型](../../attitude_learning/lstm.py)、[训练](../../attitude_learning/lstm_train.py)、[离线与仿真](../../attitude_learning/lstm_run.py)、[评分](../../attitude_learning/lstm_score.py)、[恢复及 GUI 核验](../../attitude_learning/lstm_details.py)、[实跑计时](../../attitude_learning/lstm_live.py)、[绘图](../../attitude_learning/lstm_plots.py)。只扩展 [closed_loop.py](../../attitude_learning/closed_loop.py) 的演示参数，原有 PID 与 MLP 入口仍可用。
- 试运行的三份日志为 [5](../../results/phase6/smoke5.log)、[10](../../results/phase6/smoke10.log)、[25](../../results/phase6/smoke25.log)。每模型先完成水平、镇定、滚转、俯仰、偏航、组合、正弦七项。5 帧三种子完成训练和接口核验后才开始另外两组。时间顺序以各作业日志为准。
- 每次正式仿真写入独立 NPZ，包含动作前后状态、指令、当前九维输入、网络原始与裁剪后增量、公共 PWM、电机 PWM 和 RPM、终止标志、计时，适用时包含噪声观测及力矩。各目录 runs.jsonl 记录步数、终止标记、哈希、惯量等，meta.json 给出模型与协议来源。使用自己生成的状态独立重建每个历史窗口，网络批量复算与在线最大差约 0.00152 ΔPWM。严格与放宽模式停止前的共同数组完全一致。
- [统计目录](../../results/phase6/stats/)包含个体值和以 _groups 结尾的均值、标准差。scored 各控制器下的 segments.csv 保存每段偏差、调节、超调，audit.json 保存核验记录。22 个控制器每个 160 条记录，加上每个控制器 16 个放宽 2 秒截面，共 3872 行评分，不能把截面当作新增仿真。离线 MLP 使用冻结权重重新推理并与旧存档逐值核对。
- 结果约 631 MiB，权重目录约 400 KiB。.gitignore 新增 /results/phase6/runs/*/*.npz，大型轨迹留在本地。交付备份需包含被忽略的阶段二、五、五补充与六的 NPZ。单独 Git 检出不含全部实验材料。

## 4. 运行命令

完整复现使用 `bash scripts/recheck_phase6.sh`。脚本使用独立临时目录，链接原项目解释器和旧输入，输出新结果。要求具有本机原始 CPU 编号的 Linux 主机和 X11 图形显示。不同 CPU 拓扑需调整 scripts/train_phase6.sh 的 taskset 绑核。快速核验 `bash scripts/recheck_phase6.sh --probe` 已通过，完整训练未重复执行第二遍。

以下是本次执行的核心命令。已存在训练或仿真目录时使用上方独立复现脚本。先验证 5 帧后，本次 25 帧、10 帧并发训练及分批评分。复现脚本按顺序运行以减少竞争。控制频率不受训练并发影响。

```bash
cd /home/yanzu/桌面/创新实践大类
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q tests/test_phase6.py
bash scripts/train_phase6.sh 5
.venv/bin/python -u -m attitude_learning.lstm_run mlp
.venv/bin/python -u -m attitude_learning.lstm_score archive
bash scripts/run_phase6_group.sh 5
bash scripts/phase6_gui.sh
bash scripts/train_phase6.sh 25
bash scripts/train_phase6.sh 10
bash scripts/run_phase6_group.sh 10
bash scripts/run_phase6_group.sh 25
bash scripts/phase6_finish.sh
.venv/bin/python -m pytest -q tests
sha256sum -c results/phase6/before.sha256
```

GUI 演示使用上方环境变量。每次指定新目录，可切换控制器或 LSTM 检查点。实际验证的是默认 LSTM-5 种子 14，轨迹 47，3 秒、720 步，NVIDIA RTX 4060 Laptop GPU、OpenGL 3.3，检测到 1024×768 窗口，退出码 0。[逐数组比较](../../results/phase6/details.log)除计时外与无界面结果一致。依据窗口、进程和日志验证，未做人工逐帧评价。

```bash
demo=$(mktemp -d)
.venv/bin/python -m attitude_learning.closed_loop demo "$demo/pid" --controller pid --episode 47 --gui
.venv/bin/python -m attitude_learning.closed_loop demo "$demo/mlp" --controller mlp --episode 47 --gui
.venv/bin/python -m attitude_learning.closed_loop demo "$demo/lstm" --controller lstm --episode 47 --gui
.venv/bin/python -m attitude_learning.closed_loop demo "$demo/lstm25" --controller lstm --episode 47 --gui \
    --lstm-checkpoint checkpoints/phase6/LSTM-25_20261214/best.pt
```

## 5. 下一阶段建议

建议答辩用同输入的 H5-S1-600 和 LSTM-5 说明架构差异，再用 LSTM-25 种子 16 的 5007 越界和种子 15 的撤力后高度下降说明低离线误差的局限。与轨迹 47 正常响应对照，分开报告达标、完整与恢复。时延同时给出独立串行和并发实测。未制作第七阶段报告、PPT 或录屏。
