# 第四阶段 · 闭环方法、指标与复现

[验收与主表](PHASE4_STATUS.md) · [第二阶段字段](../phase2/PHASE2_DATASET.md) · [第三阶段模型](../phase3/PHASE3_MLP_TRAINING.md) · [正式数据](../../results/phase4/formal/)

## 1. 反馈路径及公平性

[环境日志](../../results/phase4/environment.log)记录 Ubuntu 20.04.6、Python 3.11.16、PyTorch 2.8.0+cpu、PyBullet 3.2.7、gym-pybullet-drones 2.1.0。固定源码版本 e712698a05a80728b06572819dcf044596707754。未更新依赖。权重为 [best.pt](../../checkpoints/phase3/best.pt)，SHA-256 为 `f9b21a897fc500205794bf000281817047386e62aead1c5c10d7916e47c81190`。第 211 轮，9→64→64→3，ReLU，4,995 参数，history_len=1，CPU 单线程，eval 和 inference_mode。

[运行入口](../../attitude_learning/closed_loop.py)核验权重、上游版本、训练时四份清单的哈希、官方常数、频率和限幅。[共享循环](../../attitude_learning/flight.py)每次新建独立 CtrlAviary 和 CF2X，Physics.PYB，初始位置 (0,0,2) m，初始速度与角速度为零，物理与控制频率均为 240 Hz。只在开头 reset。每步从 env.step 返回的观测中取得下一次输入，GUI 跟随仅调整相机。

| 环节 | 官方 PID | MLP |
|---|---|---|
| 反馈 | 自己的当前状态、参考、内部历史 | 自己的当前状态与参考 |
| 姿态内环 | Expert.act 调用官方 _dslPIDAttitudeControl，原增益，目标速率零，首帧历史取实测姿态 | 仅调用 Predictor.raw 推理。常数取自 CF2X 对象，不调用其姿态算法 |
| 输入 | 官方旋转约定，见第二阶段 | 拼接 state[7:10]、state[13:16]、target，依次为当前 RPY (rad)、世界角速度 (rad/s)、当期目标 RPY (rad) |
| 执行 | 官方返回 RPM，逐帧与共享 mix 校验 | 用训练集参数标准化、反标准化，再由 mix 完成轴限幅和电机映射 |

复用 [common_pwm 和 mix](../../attitude_learning/pid_controller.py)。倾斜补偿悬停推力使用当前 Roll、Pitch，垂直比例以 0.7 为下限。三轴增量裁剪至 ±3200，官方混控后 PWM 在 20000–65535 内，转速为 0.2685 × PWM + 4070.3，环境再按 CF2X 的最大 RPM 裁剪。选择 raw 可保留网络限幅前输出，一次前向即可记录裁剪标志。混控使用的 u 与 Predictor.predict 输出一致，逐帧记录另用批量推理核对，数值容差 0.02 ΔPWM。

运行时从 [测试索引](../../datasets/phase2/formal/index/splits.json) 和 [指令规格](../../datasets/phase2/formal/episodes.json) 读取种子、初始姿态和指令参数，通过 references 重建参考。运行器不读取 PID 轨迹 NPZ 或第三阶段预测。两种控制器分别积分物理状态。仅离线核验时读取专家数组，未设置并行诊断 PID。控制器差异图比较两个独立闭环在同一时刻的量，不能解释为同一输入上的动作误差。

## 2. 试运行、实验配置及指标

[试运行](../../results/phase4/smoke/)在正式实验前执行。4 秒水平保持，另五项各 1 秒。小初偏为 (+3,−3,+5)°，单轴目标依次为 Roll +5°、Pitch −5°、Yaw +8°，组合目标 (+4,−4,+6)°。水平保持全程最大误差 0.00251°，其余五项末 0.2 秒最大误差分别为 0.01248°、0.01029°、0.01778°、0.00776°、0.04763°。[测试代码](../../tests/test_phase4.py)额外在禁止调用 PID 控制方法的条件下验证 24 步实时反馈。

正式实验使用 [config.json](../../results/phase4/formal/config.json) 中的参数。每个 ID 先 PID 后 MLP，种子为 42000 + ID，水平保持另用 43000。对相同初值重复运行用于核对可复现性，不增加独立样本数。

| 工况 | ID | 每条步数 | 时长 |
|---|---|---:|---:|
| 镇定 | 255, 10, 120, 15, 235, 80 | 300 | 1.25 s |
| 单轴阶跃 | 106, 46, 201, 291, 146, 161 | 720 | 3 s |
| 多轴阶跃 | 47, 122, 7, 17, 297, 217 | 720 | 3 s |
| 正弦 | 183, 168, 203, 88, 293, 163 | 960 | 4 s |
| 随机组合 | 209, 39, 264, 194, 49, 199 | 960 | 4 s |
| 水平保持 | −1 | 960 | 4 s |

[指标程序](../../attitude_learning/closed_metrics.py)读取原始 NPZ，核对哈希和计划清单。规则在首次试运行前设定并随各批次保存。

- 在每个动作前时间 t=k/240 s 计算 e=RPY(t)−目标(t)，换算为度。实际范围不跨偏航环绕点。MAE 为平均绝对误差，RMSE 为平方误差均值开方，peak 为最大绝对分量。分轴各自统计，综合按所有有效控制帧与轴合并。初始偏差和指令突变帧均保留，不平移参考修正滞后。
- 非有限指令拒绝执行。步后接触、状态非有限、高度低于 0.2 m、绝对 Roll 或 Pitch 超过 45°、绝对 Yaw 超过 90°、环境终止或截断均停止，保留已执行帧。时长为实际步数除以 240。提前停止按失败计入分母，单条误差只覆盖已记录区间。分类误差只合并双方均完整的配对，报告 paired 和 frames。完整但未达标的记录仍进入汇总。本轮无提前停止或运行异常。
- 镇定为一段，两类阶跃各四段（0、0.75、1.50、2.25 秒切换）。每段最后 48 帧所有轴绝对误差均 ≤1° 才通过，任一段未达标即整条失败。水平保持要求所有帧均 ≤1°。连续指令每条合并 RMSE ≤5° 才通过。阈值只用于本阶段结果分类，未影响控制输出。
- 调节时间为相对段起点首次进入 ±1° 并保持至段末且持续至少 48 帧的时刻，未满足时留空。三轴联合按逐帧最大绝对误差计算。超调量为沿指令变化方向越过目标的最大角度，取正部，单位为度。首段相对实测初值，后续相对上段目标，未变化轴留空。稳态采用段末 48 帧的 MAE、分轴有符号均值及峰峰值表征，有限窗口不代表无限时域。正弦和随机指令不计算这组阶跃指标。
- 三轴限幅率按对应分量实际被裁剪的帧数除以总帧数，任一轴单独去重。电机 PWM、环境 RPM 按任一通道实际发生裁剪的帧数统计。水平位移为相对原点的平面欧氏距离，高度和位置用步后观测。
- [计时](../../results/phase4/metrics/timing.json)用 perf_counter_ns，每条第一步也计入。infer_us 覆盖输入检查、归一化、模型前向、反归一化和输出检查。control_us 从特征拼接到生成 RPM，包括推理、总推力、轴限幅和混控。统计 30 条 MLP 和保持共 22,920 帧。两者分别为均值 42.66 / 55.42 µs，P95 为 45.50 / 59.20 µs，P99 为 60.02 / 75.74 µs，最大 444.64 / 489.50 µs。本机两项超周期计数均为 0，不含完整仿真及系统调度开销。

原始文件按控制器与 ID 命名。公共字段含 episode_id、step、time_s、dt、state、target、next_state、base_pwm、u_raw、u、axis_clip、pwm、motor_clip、rpm_cmd、rpm、env_clip、contact、unsafe、done。MLP 另存 x 和两项微秒计时，PID 另存官方内部历史、积分和混控校验误差。每批次 runs.jsonl 记录文件名、哈希、计划与实际步数和停止标记。性能失败另见 failures.json。

## 3. 镇定、阶跃和稳态

[分段原表](../../results/phase4/metrics/segments.csv)逐轴保存超调、调节时间、尾段偏差和波动。下表每格为 PID / MLP。平均调节时间按段，平均超调按发生指令变化的轴与段，尾段 MAE 按全部分量。所有段均满足调节判据。

| 工况 | 段数 | 平均调节时间 (s) | 平均超调 (°) | 最大超调 (°) | 尾段 MAE (°) | 尾段最大误差 (°) |
|---|---:|---:|---:|---:|---:|---:|
| 镇定 | 6 | 0.4090 / 0.4083 | 0.00812 / 0.00051 | 0.0383 / 0.0024 | 0.01083 / 0.00327 | 0.0383 / 0.0106 |
| 单轴 | 24 | 0.3370 / 0.3377 | 0.00091 / 0.00042 | 0.0104 / 0.0101 | 0.03618 / 0.04498 | 0.6595 / 0.6544 |
| 多轴 | 24 | 0.4116 / 0.4115 | 0.01053 / 0.01191 | 0.2246 / 0.2366 | 0.12884 / 0.14104 | 0.8190 / 0.8467 |

[绘图程序](../../attitude_learning/closed_plots.py)在各类中选最接近 MLP 轨迹 RMSE 中位数的样本，等距取较小 ID。标准曲线左侧是参考和响应，右侧是 MLP 减 PID，避免曲线重叠掩盖差异。另保留极值和未达标案例。

![初始镇定 15](../../results/phase4/figures/settle.png)

![最大初始偏差 80](../../results/phase4/figures/large.png)

轨迹 80 初始 (−11.888,+16.204,+30.655)°。两者在半秒内回到误差带。本结论仅覆盖这组初值及已测试的 1.25 秒窗口。

![单轴阶跃 46](../../results/phase4/figures/single.png)

![多轴阶跃 7](../../results/phase4/figures/multi.png)

多轴共 24 段，前 100 ms 两控制器姿态差 RMSE 为 0.0941°，末 200 ms 为 0.0299°。按第 1–4 段分别为 0.0350°、0.0941°、0.0783°、0.0419°。过渡期差异会放大，四段间没有持续递增。最大分量差 0.7563° 出现在 122。三轴裁剪帧占比 Roll/Pitch/Yaw 在 30 条测试上分别为 PID 1.712/1.790/3.575%，MLP 0.961/0.902/1.735%。较低的裁剪率不能直接视为更好跟踪。两者都没有电机或环境转速裁剪。

![轨迹 122 三轴误差](../../results/phase4/figures/errors.png)

![轨迹 122 三轴指令、公共 PWM 和四电机转速](../../results/phase4/figures/actions.png)

水平保持中，MLP 的首帧增量为 (+5.771,−4.178,+4.622) ΔPWM，最后一秒最大绝对动作仅 0.000487 ΔPWM。姿态停在微小非零偏差附近。PID 姿态与三轴增量均为零。MLP 水平位移最大 3.59 mm，未测更长时段或有扰动情形。

![水平保持，角度以千分之一度表示](../../results/phase4/figures/hold.png)

## 4. 正弦未达标和随机轨迹 194

![正弦代表轨迹 203](../../results/phase4/figures/sine.png)

![性能未达标轨迹 168](../../results/phase4/figures/failure.png)

168 的 Yaw 参考幅值为 19.719°，频率 0.907 Hz。PID 和 MLP 的 Yaw RMSE 分别为 7.406° 与 7.404°，Roll 为 5.160° 与 5.176°。用第 0.5 秒至结束的各轴响应对参考同频正弦、余弦和常数项做最小二乘拟合，按相位差换算等效滞后。Yaw 拟合幅值为 17.364° 与 17.393°，均滞后约 93 ms。Roll 拟合幅值为 9.108° 与 9.097°，低于 11.510° 的参考，均滞后约 123 ms。这是响应相位差的描述，不能当成程序计算延迟。两条响应的相互差异 RMSE 仅 0.0393°，主要现象是两者共同存在幅值衰减与滞后。未通过改变增益或前馈做因果验证。

![随机组合 194 全程](../../results/phase4/figures/random.png)

![轨迹 194 前 250 毫秒](../../results/phase4/figures/case194.png)

194 初始 Pitch −1.4153°，当期目标 +0.7290°。三轴初始目标为 (+12.289,+0.729,−24.595)°。两控制器 Roll、Yaw 指令均为 +3200、−3200 ΔPWM。PID 的 Pitch 指令为 −1883.02，MLP 为 +1114.32。模型在第 2 步（从 0 编号，8.33 ms）输出 −527.25。首步 PID 的 Pitch 变化 −0.0160°，MLP 为 +0.0133°。相对专家方向不同，并不意味着当期 Pitch 必然远离参考。首步后两者对新参考的绝对误差分别从 2.1443° 降至 2.1103° 与 2.0810°，此时指令也在变化。

两条 Pitch 响应在第 10 步相差 0.1769°，100、200、500 ms 时分别为 0.0852°、0.0417°、0.0297°。MLP 全程三轴 RMSE 为 3.8430°，PID 为 3.8423°。末 0.2 秒 MLP 最大绝对姿态误差为 0.1109°。两者独立运行，未向 MLP 注入专家修正。该轨迹表明首帧动作误差没有引发持续分离，不能推广至所有反号样本。[逐帧数据](../../results/phase4/metrics/case194.csv)

## 5. 离线误差与闭环结果

[分析程序](../../attitude_learning/closed_analysis.py)仅在仿真结束后关联第三阶段保存的限幅后动作误差。对 30 条轨迹分别计算离线动作 RMSE、两个闭环的姿态差 RMSE、各自相对指令的跟踪 RMSE。第一项单位为 ΔPWM，后两项为度，不直接比较数值大小。

![离线误差和两种闭环指标](../../results/phase4/figures/offline.png)

- 离线动作 RMSE 与两控制器姿态差 RMSE 的样本 Pearson 相关系数为 0.868。与跟踪 RMSE 增量（MLP 减 PID）的相关系数为 0.428。前者衡量模仿差异，后者衡量任务误差变化。轨迹 255 的离线误差为 253.09 ΔPWM，跟踪 RMSE 增量仅 0.0149°。轨迹 168 的离线误差为 115.53 ΔPWM，两者均未达标。样本按五类混合，难度和指令类型可能同时影响两个量，不作因果解释。
- [覆盖检查](../../attitude_learning/closed_coverage.py)以冻结统计量标准化九维输入，计算每个闭环帧到 175,680 个训练输入的最近欧氏距离。PID、MLP 中位数为 0.5810、0.5838，P95 为 1.1614、1.1639。按此指标没有观察到整体大幅偏移。MLP 的最大轴姿态误差 ≥10° 时距离中位数为 0.8330，低于 10° 时为 0.5605。训练集大误差帧为 13,590（7.74%）。大误差处覆盖相对稀疏，但这个距离不衡量局部动力学或完整 PID 记忆，也不能单独解释 194 的反号。
- 官方内环使用欧拉角历史差分，Yaw 还包含积分项。单帧 MLP 输入只有世界系角速度、当前与目标姿态。两条路径可访问的信息不同。初始帧从静止起步，不能把 194 首帧归因于长期积分累积。本轮没有历史窗口对照、训练规模对照或参数扰动证据。

## 6. 运行与复核

以下命令从项目根目录运行，使用项目 .venv，保留 300 个阶段二正式文件及阶段三预测用于事后复核。实际运行目录为 results/phase4，重跑时用新的空目录。输出子目录禁止覆盖，GUI 需要 X11 和 OpenGL。

```bash
cd /home/yanzu/桌面/创新实践大类
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
set -eo pipefail
set -C
out=$(mktemp -d)
echo "$out"
.venv/bin/python -u -m attitude_learning.closed_loop smoke "$out/smoke" > "$out/smoke.log" 2>&1
.venv/bin/python -u -m attitude_learning.closed_loop formal "$out/formal" > "$out/formal.log" 2>&1
bash scripts/phase4_gui.sh "$out"
.venv/bin/python -m attitude_learning.closed_metrics "$out" > "$out/metrics.log" 2>&1
.venv/bin/python -m attitude_learning.closed_analysis "$out" > "$out/analysis.log" 2>&1
.venv/bin/python -m attitude_learning.closed_coverage "$out" > "$out/coverage.log" 2>&1
.venv/bin/python -m attitude_learning.closed_plots "$out" > "$out/plots.log" 2>&1
```

原始执行日志包括 [smoke](../../results/phase4/smoke.log)、[formal](../../results/phase4/formal.log)、[指标](../../results/phase4/metrics.log)、[分析](../../results/phase4/analysis.log)、[覆盖](../../results/phase4/coverage.log)与[选图 ID](../../results/phase4/plots.log)。本次在 smoke 后先执行下方第一条测试，再进行正式实验。脚本 phase4_gui.sh 默认输出 results/phase4，实际直接执行 bash scripts/phase4_gui.sh。以下测试和复跑脚本针对本轮存档。

```bash
.venv/bin/python -m pytest -q -s tests/test_phase4.py -k 'smoke or no_pid'
.venv/bin/python -m pytest -q -s tests/test_phase4.py
bash scripts/recheck_phase4.sh
.venv/bin/python -m pytest -q -s tests/test_phase4.py tests/test_phase3.py tests/test_phase2.py
```

第二至第四阶段 34 项通过，13 条上游 pkg_resources 弃用与 Gymnasium Box 边界精度警告。额外的短记录、超调、调节时间测试使用构造数组，仅用于程序验证，未并入实验。第二阶段 test_replay 重跑原工况用于回归验证，不写入训练集。[复跑脚本](../../scripts/recheck_phase4.sh)在临时目录独立生成全部 62 次 DIRECT 结果并比较数组与指标，排除计时项。

### 答辩 GUI 入口

使用新的输出目录，--controller 选择 pid 或 mlp，--episode 可填上表任一 ID。缺省演示 47，多轴阶跃 3 秒，−1 表示水平保持。图形模式按仿真时间进行等待并移动相机，无控制辅助。

```bash
demo=$(mktemp -d)
.venv/bin/python -u -m attitude_learning.closed_loop demo "$demo/pid" --controller pid --episode 47 --gui
.venv/bin/python -u -m attitude_learning.closed_loop demo "$demo/mlp" --controller mlp --episode 47 --gui
```

本机真实执行了两条 GUI 路径，分别创建 NVIDIA RTX 4060 Laptop GPU 的 OpenGL 3.3 上下文，X11 检测到 1024×768 窗口。两次各完成 720 步、退出码 0，除运行计时外全部数组与对应 DIRECT 一致。依据进程、窗口和轨迹验证，未做人工逐帧观感评价。
