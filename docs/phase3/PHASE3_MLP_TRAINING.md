# 第三阶段 · MLP 训练、测试与复现

[验收结论](PHASE3_STATUS.md) · [正式集](../../datasets/phase2/formal/) · [配置和归一化](../../checkpoints/phase3/config.json) · [误差明细](../../results/phase3/test/metrics.csv)

## 1. 数据和模型约定

使用 [splits.json](../../datasets/phase2/formal/index/splits.json) 中的完整轨迹 ID。训练阶段只打开 train 和 val 的 NPZ，模型确定后才在评估程序中打开 test。读取时用第二阶段 make_splits 核对索引，实际按文件中的 ID 和顺序取样。检查原始 NPZ 数量、逐文件 SHA-256、240 Hz 时钟、字段有限性、姿态时序、专家动作及 RPM 重放。索引、数据配置、轨迹规格与逐文件哈希清单的 SHA-256 均写入模型。评估时核对这些文件，未使用 pilot、演示或全量质量报告中的统计量拟合模型。

| 划分 | 轨迹 | 帧 | 专家任一轴限幅帧 |
|---|---:|---:|---:|
| 训练 | 240 | 175680 | 7734 |
| 验证 | 30 | 21960 | 937 |
| 测试 | 30 | 21960 | 943 |
| 合计 | 300 | 219600 | 9614 |

每条轨迹调用 [read_episode、check_episode 和 xy](../../attitude_learning/dataset.py)。每步仅取动作前的状态及当期参考。后继状态、专家动作、积分和先前 RPM 只参与数据检查或标签核对，不进入输入。

| 顺序 | 来源 | 单位 | 训练集均值 | 训练集标准差 |
|---|---|---|---|---|
| x 0–2 | state[7:10] 当前 Roll、Pitch、Yaw | rad | 0.002003, 0.001699, 0.000801 | 0.088973, 0.086710, 0.174209 |
| x 3–5 | state[13:16] 世界角速度 x、y、z | rad/s | 0.001084, −0.001593, 0.004067 | 0.389593, 0.381162, 0.779025 |
| x 6–8 | target 当期目标 Roll、Pitch、Yaw | rad | 0.002213, 0.001284, 0.001465 | 0.104182, 0.101994, 0.190497 |
| y 0–2 | u 专家限幅后 Roll、Pitch、Yaw 增量 | ΔPWM | 0.647921, 0.250093, 0.545265 | 521.363905, 506.679385, 794.015044 |

表中数值经过舍入。训练和预测直接使用配置中的全精度参数。不同输入列的标准差约在 0.087 至 0.779 之间，输出中 Yaw 与 Pitch 的方差比约 2.46。按列 Z-score 减小尺度对优化的影响，让损失按各轴自身波动尺度衡量误差。它也使相同绝对 PWM 误差在标准差较小的轴上权重更高，因此同时报告原始单位误差。

```text
z_x = (x − μ_x) / σ_x                 z_u = (u − μ_u) / σ_u
loss = mean((MLP(z_x) − z_u)²)
raw = MLP(z_x) × σ_u + μ_u           bounded = clip(raw, −3200, 3200)
```

参数用训练帧 float64 计算，标准差分母为 N，网络张量为 float32。raw 指网络反归一化后的预测，与专家诊断字段 u_raw 含义不同。监督标签始终为 u，单位为混控前三轴 PWM 增量，不能换作 N·m。未进行重采样或丢弃限幅样本。按控制帧等权训练，因此长轨迹贡献更多样本。

统一 [MLP](../../attitude_learning/models.py) 输入宽度为 9 × history_len。对每个轨迹单独截取完整窗口，按最早帧到当前帧展开，标签取窗口末帧。长度不足时不生成样本。当前长度 1，保留所有帧，无预热。未来若设置更长窗口，需要重新训练并在推理时提供同样的完整窗口。未在此阶段定义控制接管或补帧策略。

## 2. 训练过程

- Linear(9,64) → ReLU → Linear(64,64) → ReLU → Linear(64,3)，含偏置 640 + 4160 + 195 = 4995 个参数。
- PyTorch CPU 单线程，Python、NumPy 和 PyTorch 随机种子均为 20261214，启用确定性算法。TensorDataset、RandomSampler 和 DataLoader 每轮无放回打乱训练帧，批量 1024，保留最后的 576 帧。每轮 172 次更新，合计 41,280 次。
- Adam 默认 β=(0.9,0.999)，无权重衰减。初始学习率 0.001，CosineAnnealingLR 周期参数 T_max=240，最低 0.00001，每轮训练结束后更新，最后一轮使用 0.0000100424。以归一化、预测限幅前的验证 MSE 严格下降为准，连续 35 轮无改善停止。训练过程中保留最佳参数的深拷贝，结束时写出最佳权重。
- 两条曲线都用每轮更新结束的同一版权重计算完整分区 MSE。每个批次检查梯度全局 L2 范数是否有限，阈值为无穷大，不裁剪有限梯度。全程最高 1.39618（第 50 轮）。未出现非有限梯度或损失。

| Epoch | Train MSE | Val MSE | 说明 |
|---:|---:|---:|---|
| 1 | 0.489888 | 0.495926 | 第一轮更新后 |
| 40 | 0.054297 | 0.078099 | 初期快速下降 |
| 120 | 0.031242 | 0.059441 | 验证改善放缓 |
| 211 | 0.027012 | 0.056031 | 验证最优，已保存 |
| 240 | 0.026838 | 0.056062 | 达到预算，未触发早停 |

后期验证损失趋于平台，训练损失仍在下降。最佳轮验证损失约为训练损失的 2.07 倍，存在泛化差距。最后 29 轮验证集未再改善，未观察到持续明显发散。保持基础网络和原始损失，未依据独立测试结果调整训练。正式训练循环耗时 61.453 秒，包含加载和检查等的程序计时 63.662 秒，不含 Python 启动和导入。相同配置复训的训练循环耗时 61.789 秒。另用复训权重[复核测试与绘图](../../results/phase3/recheck_test.log)，逐帧预测、指标、诊断文件和七张图均逐字节一致。两个运行使用同一种子，不能用于估计跨种子方差。

![收敛曲线，纵坐标为对数](../../results/phase3/figures/loss.png)

## 3. 独立测试的读法

保存的 [predictions.npz](../../results/phase3/test/predictions.npz) 按 test 列表逐轨迹、逐帧排列。episode_id、step、time_s、kind 可回查数据，x 和 u 为输入和标签，axis_clip 来自专家，raw、bounded 及 error 分别是限幅前预测、限幅后预测和 bounded − u。attitude_deg 为动作前三轴目标与实际姿态绝对差最大值（度），此批数据未跨偏航环绕点。amplitude_pwm 为专家 u 的最大轴绝对值。

[metrics.csv](../../results/phase3/test/metrics.csv) 每个分组均有 raw、bounded、zero 三种方法和 all、Roll、Pitch、Yaw 四种统计口径。令 e 为预测减标签，MSE、RMSE、MAE 分别为平均平方误差、MSE 的平方根、平均绝对误差。bias 为有符号均值，p50、p90、p95、p99、max_abs 统计绝对值。all 直接合并三轴的全部分量，frames 仍按帧计数。normalized_mse 为 mean((e/σ_u)²)。仅 raw 的该列直接对应训练目标。下表汇总全部 21,960 帧。

| 方法 | 标准化 MSE | MSE (ΔPWM)² | RMSE ΔPWM | MAE ΔPWM | P95 ΔPWM |
|---|---:|---:|---:|---:|---:|
| 零输出 | 0.978340 | 381486.37 | 617.65 | 269.20 | 1053.68 |
| MLP 原始输出 | 0.046782 | 14343.34 | 119.76 | 68.90 | 207.56 |
| MLP 限幅后 | 0.044126 | 13536.47 | 116.35 | 66.72 | 200.88 |

602 帧至少一个预测分量触发限幅，Roll、Pitch、Yaw 分别为 215、192、388 帧，同一帧可多轴触发。这 602 帧专家也至少有一轴限幅，未核定为同轴命中率。全体分量限幅前后平均绝对差 2.17，最大差 1399.10 ΔPWM。标签已在约束区间内，所以对同一预测投影到区间不会增大逐分量绝对误差。预测限幅次数不代表下游电机饱和次数。

![逐轴散点，虚线为完全一致](../../results/phase3/figures/scatter.png)

![有符号残差，纵轴对数计数](../../results/phase3/figures/errors.png)

### 分组结果

以下为三轴汇总，除最后一列外均为限幅后 MLP。误差单位为 ΔPWM。各类分组分别统计，不能跨组相加。

| 工况 | 帧数 | RMSE | MAE | P95 | 最大绝对误差 | 零输出 RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 初始镇定 | 1800 | 168.43 | 56.01 | 205.01 | 2365.87 | 719.81 |
| 单轴阶跃 | 4320 | 45.36 | 31.11 | 85.88 | 669.79 | 534.02 |
| 多轴阶跃 | 4320 | 151.38 | 75.33 | 273.64 | 2155.06 | 932.44 |
| 正弦 | 5760 | 101.97 | 78.67 | 198.35 | 1289.16 | 435.34 |
| 随机组合 | 5760 | 116.68 | 78.39 | 228.05 | 2997.34 | 486.85 |
| [0°, 1°) | 6179 | 37.90 | 26.03 | 81.53 | 190.12 | 60.90 |
| [1°, 5°) | 8692 | 83.83 | 62.08 | 167.87 | 782.00 | 333.27 |
| [5°, 10°) | 5422 | 118.68 | 89.80 | 234.20 | 881.32 | 509.56 |
| ≥10° | 1667 | 300.91 | 166.74 | 605.83 | 2997.34 | 1894.22 |
| 专家未限幅 | 21017 | 93.93 | 62.04 | 187.77 | 1595.72 | 370.05 |
| 专家任一轴限幅 | 943 | 344.34 | 171.19 | 750.43 | 2997.34 | 2414.94 |
| 专家幅值 [0,10) | 1899 | 33.11 | 21.72 | 71.91 | 158.47 | 3.65 |
| [10,100) | 5882 | 57.16 | 39.00 | 120.20 | 447.50 | 38.89 |
| [100,500) | 7701 | 87.38 | 64.31 | 179.93 | 681.26 | 197.71 |
| [500,1500) | 4840 | 122.35 | 89.86 | 241.22 | 1029.71 | 550.72 |
| [1500,3200) | 695 | 217.57 | 148.15 | 465.14 | 1595.72 | 1258.10 |
| 3200 | 943 | 344.34 | 171.19 | 750.43 | 2997.34 | 2414.94 |
| 阶跃开始后 100 ms | 1152 | 242.84 | 122.82 | 519.38 | 2155.06 | 1881.74 |
| 阶跃段余下 650 ms | 7488 | 73.04 | 42.51 | 125.15 | 957.34 | 348.38 |
| 仅阶跃起始帧 | 48 | 130.50 | 70.49 | 351.20 | 467.18 | 2612.79 |

单轴与多轴阶跃各 6 条，每条 4 段，起始步号为 0、180、360、540，含初始给定和回零。每段前 24 帧定义为过渡窗口，首帧包含在其中。首帧 RMSE 比过渡窗口整体低，只看指令跳变瞬间会低估过渡难度。下图按测试清单顺序选首条多轴阶跃轨迹 47，横轴为 PID 记录的时间，模型从未接管动力学。

![多轴阶跃的三轴动作对照](../../results/phase3/figures/commands.png)

![分激励误差](../../results/phase3/figures/kind.png)

![分姿态误差](../../results/phase3/figures/attitude_deg.png)

专家限幅帧占 4.29%，贡献 37.61% 的平方误差。≥10° 的帧占 7.59%，贡献 50.78%。两者存在交集。低幅值两档的 RMSE 均高于零预测，九维全零输入的模型输出约为 (5.77, −4.18, 4.62) ΔPWM。分组使用真实标签，未来不能根据该分组直接切换控制器。最大偏差样本及可能原因见[验收报告第 3 节](PHASE3_STATUS.md)。

## 4. 加载和预测

从项目根目录运行。下面读取一帧已有轨迹，使用控制器对象中的 CF2X 常数，全程不调用专家的 act 或环境的 step。

```python
import numpy as np
from attitude_learning.dataset import read_episode
from attitude_learning.models import Predictor
from attitude_learning.pid_controller import Expert, common_pwm, mix

policy = Predictor("checkpoints/phase3/best.pt")
d = read_episode("datasets/phase2/formal", 47)
s, target = d["state"][0], d["target"][0]
x = np.r_[s[7:10], s[13:16], target]
command = policy.predict(x)
m = Expert(s).pid
u, pwm, clipped, rpm = mix(m, common_pwm(m, s[7:10]), command)
print(command, rpm)
```

Predictor 在 CPU 用 weights_only=True 读取参数，核对控制接口，进入 eval 和 inference_mode。输入为形状 (9,) 或 (B,9) 的原始单位数组，返回 (3,) 或 (B,3)。宽度不符、NaN 和无穷大会被拒绝。predict 自动归一化、推理、反归一化和限幅。raw 仅供诊断。共享 mix 还会按电机范围 20000–65535 裁剪并转为 RPM。测试中全部单帧通过混控，电机 PWM 裁剪为 0。未测试环境执行或动力学反馈。

同样批次形状下保存前后整份验证集结果逐值一致。单帧与批量浮点计算存在微小差异，测试集最大为 0.005182305 ΔPWM，低于 0.01 的测试容差。

## 5. 实际命令和复现

在项目根目录执行。使用保留的 300 个正式 NPZ，Git 单独检出仅有数据清单时需先恢复轨迹文件。以下为本轮使用的核心命令。训练、评估、绘图入口分别要求目标目录不存在，避免覆盖本轮成果。日志使用 Bash 防覆盖重定向。绘图首次输出为 plots.log，初稿移至临时目录后再次用相同命令生成 plots_final.log。

```bash
cd /home/yanzu/桌面/创新实践大类
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
set -eo pipefail
set -C
.venv/bin/python -m pip check
mkdir -p results/phase3
.venv/bin/python -u -m attitude_learning.train > results/phase3/train.log 2>&1
.venv/bin/python -u -m attitude_learning.evaluate > results/phase3/test.log 2>&1
bash scripts/recheck_phase3.sh > results/phase3/recheck.log 2>&1
.venv/bin/python -m attitude_learning.visualize > results/phase3/plots_final.log 2>&1
.venv/bin/python -m pytest -q -s tests/test_phase3.py > results/phase3/tests.log 2>&1
.venv/bin/python -m pytest -q tests/test_phase2.py -k 'not test_replay' > results/phase3/phase2_offline.log 2>&1
```

**已有成果时直接复跑下列命令**，在新临时目录独立训练、测试、绘图，保留所有原文件。脚本 recheck_phase3.sh 也可单独运行，只复训并比较权重、配置与除耗时以外的逐轮记录。测试文件默认针对本轮存档。

```bash
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
set -eo pipefail
out=$(mktemp -d)
echo "$out"
.venv/bin/python -u -m attitude_learning.train --output "$out/train" --checkpoint "$out/model" > "$out/train.log" 2>&1
cmp checkpoints/phase3/best.pt "$out/model/best.pt"
.venv/bin/python -u -m attitude_learning.evaluate --checkpoint "$out/model/best.pt" --output "$out/test" > "$out/test.log" 2>&1
cmp results/phase3/test/metrics.csv "$out/test/metrics.csv"
.venv/bin/python -m attitude_learning.visualize --root "$out"
.venv/bin/python -m pytest -q -s tests/test_phase3.py
```

本机实测最佳权重 SHA-256 为 `f9b21a897fc500205794bf000281817047386e62aead1c5c10d7916e47c81190`。逐字节一致性仅在相同运行环境复核，跨 PyTorch 版本或 CPU 平台可能有差异。权重用于推理与复核，未保存 Adam 的训练中间状态。
