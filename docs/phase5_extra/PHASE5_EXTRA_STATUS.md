# 第五阶段补充验收 · MLP 预算、抗噪机制与控制边界

2026-12-15 · [项目计划](../../PROJECT_PLAN.md) · [训练、收敛和配对表](PHASE5_EXTRA_TRAINING.md) · [恢复、噪声及指令边界](PHASE5_EXTRA_ROBUSTNESS.md)

**补充实验完成。原始 MLP 基准保持不变，第六阶段继续暂缓。** 7 组各 3 种子，从头训练 21 个模型。新执行 3,180 次正式闭环仿真，共 2,546,697 个控制周期。已知基准、诊断及不同终止模式独立计分，未将对照、复核或重复时间窗当作新样本。

## 结果摘要

- 扩大预算使 D100、H5-S1 的测试集控制量 RMSE 均值从 119.78、85.01 降至 109.59、75.54 ΔPWM。固定集跟踪 RMSE 分别改变 −0.00037°、+0.00046°，均小于三个种子的配对波动。没有充分依据替换原基准。
- 原 38 条在同样规则下复测，官方 PID 24/38 达标，所有新 MLP 26/38 达标，均为 36/38 完整、2/38 越界早停。两类失败分别保留。
- 允许超过 45° 后，PID 和两个预算的 D100 在两方向 2.00 mN·m 下均能回平并跑满 5 s。H5-S1 存在超过 75° 及回平后掉高两类失败。放宽条件只用于诊断，不能改写原失败。
- 最高角度噪声单独注入时，官方 PID 轴裁剪率 99.93%，改用测量角速度的 RatePID 为 7.15%。只加速率噪声时后者升至 68.40%。验证了反馈来源对噪声敏感性的影响，未证明 MLP 具有普遍抗噪优势。
- PID 从每段 1 s 开始全部通过大阶跃，部分 MLP 在 1.5 s 仍有稳态偏差。正弦 1.25 Hz 两种相位均通过，1.35 Hz 及以上已测点均未通过。未估计连续临界值。

![固定基准分类](../../results/phase5_extra/figures/classification.png)

## 范围及可追溯性

| 协议 | 实际新增仿真 | 统计口径 |
|---|---:|---|
| 主比较固定基准 | 936 | PID、D100 / H5-S1 两版各 3 种子，共 13 个控制器 × 72 条 |
| 其余 5 组新增预算复测 | 1080 | 15 个新模型 × 72 条，旧侧读取已核验第五阶段归档 |
| 阶跃段长 | 312 | 13 × 6 条 × 4 个段长 |
| 正弦频点 | 156 | 13 × 2 种相位 × 6 个频点 |
| 脉冲 | 416 | 13 × 2 方向 × 8 档 × 2 模式，放宽模式的 2 s 截面仅为再评分 |
| 噪声 | 280 | 主比较加 RatePID 共 14 个控制器 × 20 条 |

每份固定复测含 30 条同分布、4 秒水平保持 1 条、原 38 条泛化、3 条标称对照。原 38 条已知，不能再作为盲测。完整统计表含新仿真 3180 行、旧归档 1080 行和放宽模式 208 个两秒截面，共 4468 行。测试种子和仿真帧都不用于显著性推断。只有主比较的 D100、H5-S1 与 PID 进入新增诊断，辅助 RatePID 只进入噪声实验。

基线为 95a1e87，Ubuntu 20.04.6、Python 3.11.16、PyTorch 2.8.0+cpu、PyBullet 3.2.7、gym-pybullet-drones 2.1.0（e712698）。沿用 CF2X、Physics.PYB、240 Hz 物理与控制、官方增益、公共推力、共享限幅与混控。没有真实硬件、训练数据再采集、LSTM 或额外数据划分。原第三阶段模型 SHA-256 为 `f9b21a897fc500205794bf000281817047386e62aead1c5c10d7916e47c81190`。[环境与原始权重核验](../../results/phase5_extra/environment.log) · [2,427 个既有实验文件的哈希复核](../../results/phase5_extra/preservation.log)

## 代码与结果

- 新增 [训练决策](../../attitude_learning/extra_train.py)、[协议锁定](../../attitude_learning/extra_protocol.py)、[控制器](../../attitude_learning/extra_control.py)、[批运行](../../attitude_learning/extra_run.py)、[逐次指标](../../attitude_learning/extra_metrics.py)、[配对汇总](../../attitude_learning/extra_score.py)、[噪声对照](../../attitude_learning/extra_noise.py)、[独立核验](../../attitude_learning/extra_audit.py)、[图表](../../attitude_learning/extra_plots.py)、[诊断细节](../../attitude_learning/extra_boundaries.py)、[测试](../../tests/test_extra.py)、[复现脚本](../../scripts/run_phase5_extra.sh)。train.py 和 flight.py 仅增加可选预算与角度限制参数，默认行为不变。项目计划及 .gitignore 已同步。
- [权重与完整配置](../../checkpoints/phase5_extra/)按组和种子保存。每份 best.pt 与 config.json 均含训练集归一化参数。[逐周期日志](../../results/phase5_extra/train/) · [所有模型训练表](../../results/phase5_extra/training.csv) · [调度日志](../../results/phase5_extra/train.log)。最多 6 个训练进程并行，14:45:26 至 15:00:32，约 906 秒。共 1,646,384 次梯度更新，训练循环时长相加为 4579.18 秒，有并行重叠，包含校验和存储的各作业计时合计 4638.47 秒。
- [原始轨迹](../../results/phase5_extra/runs/)以控制器分目录，meta.json 为模型来源和离线指标，runs.jsonl 记录轨迹文件码、实际步数、停止原因、哈希及回读惯量。每个 code 对应一个 NPZ。MLP 的 offline.npz 保存测试预测与标签。大体积 NPZ 保存在本地并单独忽略 Git，备份时应一并复制。工作区未提交 Git。
- [主实验](../../results/phase5_extra/primary/)与[完整七组](../../results/phase5_extra/stats/)均含 cases、individual、groups、paired_cases、paired、paired_groups、offline、offline_groups、failures 和 excluded。空白表示无适用样本或不可比，不能当作 0。保留所有未达标和提前终止样本。诊断表另有 [恢复边界](../../results/phase5_extra/bounds.csv)、[逐条脉冲](../../results/phase5_extra/pulse_endpoints.csv)、[噪声通道](../../results/phase5_extra/noise_channels.csv)、[分段尾窗](../../results/phase5_extra/step_tails.csv)及 [15 张图](../../results/phase5_extra/figures/)。

## 命令与核验

从项目根目录执行。完整复跑使用 `bash scripts/run_phase5_extra.sh`，创建独立临时目录，复用原始输入，不覆盖本轮成果。需保留本地正式数据、旧权重和第五阶段 NPZ，单独检出 Git 不含这些大文件。快速核验用 `bash scripts/run_phase5_extra.sh --probe`，已在隔离目录核对协议哈希并通过 7 项测试。完整复跑脚本按顺序运行，未再次执行全套训练。

本次直接在项目根目录执行了下列核心命令。在已有结果的目录不要直接重跑这些写入命令。正式运行按已冻结检查点分批调度，下列顺序便于复核依赖关系。

```bash
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -u -m attitude_learning.extra_train
.venv/bin/python -m attitude_learning.extra_protocol
.venv/bin/python -m pytest -qs tests/test_extra.py
.venv/bin/python -u -m attitude_learning.extra_run --stage old --workers 4
.venv/bin/python -u -m attitude_learning.extra_run --stage primary --workers 5
.venv/bin/python -u -m attitude_learning.extra_run --stage secondary --workers 4
.venv/bin/python -u -m attitude_learning.extra_score old
.venv/bin/python -u -m attitude_learning.extra_score primary
.venv/bin/python -u -m attitude_learning.extra_audit old
.venv/bin/python -u -m attitude_learning.extra_audit new
.venv/bin/python -u -m attitude_learning.extra_audit secondary
.venv/bin/python -u -m attitude_learning.extra_noise
.venv/bin/python -u -m attitude_learning.extra_score all
.venv/bin/python -m attitude_learning.extra_plots --part diagnostics
.venv/bin/python -m attitude_learning.extra_boundaries
.venv/bin/python -m attitude_learning.extra_plots --part training
.venv/bin/python -m pytest -q tests
sha256sum -c results/phase5_extra/before.sha256
```

实际首批训练创建 training_rule.json 后同步锁定模拟器矩阵并做先导校验，随后先跑原始模型。通过验证决策后，主模型开始复测。扩展组在各自训练完成后用 extra_run.launch 调度，最多 3 个并行作业，最后用 secondary 入口检查补齐。旧、新、扩展三部分的运行和核验日志分别为 [old](../../results/phase5_extra/old.log)、[new](../../results/phase5_extra/new.log)、[secondary](../../results/phase5_extra/secondary.log)，[原控制器核验](../../results/phase5_extra/audit_old.log)、[主模型核验](../../results/phase5_extra/audit_new.log)、[扩展核验](../../results/phase5_extra/audit_secondary.log)。

独立核验覆盖 NPZ 哈希、实时状态连续性、同刻参考、传感器噪声、实际脉冲、停止标志、限幅和重新构建历史后的网络批量输出。旧侧 PID 与六个主模型的 504 条固定复测对照归档逐数组一致，计时除外。[项目测试](../../results/phase5_extra/tests.log)通过 46 项，27 条上游弃用及精度转换警告。初版补充测试用列表输入训练范围时发生三项类型错误，已在打分端统一转为数组并通过[隔离复测](../../results/phase5_extra/probe_final.log)。正式运行输入原为 NumPy 数组。没有更改评分门槛。

第六阶段 LSTM 和第七阶段成果整理保留。本轮停在第五阶段补充验收。
