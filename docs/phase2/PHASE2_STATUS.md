# 第二阶段验收 · PID 专家控制与数据集构建

2026-12-14 · 《基于行为克隆的四旋翼无人机姿态控制与闭环性能研究》

**P2-01 至 P2-08 通过。** 完成官方姿态内环调用、双模式动作演示、五类指令、试采、正式采集、数据审计和整轨迹划分。正式集 300 条、219,600 个控制周期。未训练 MLP 或 LSTM，未开展学习控制闭环实验。

[项目计划](../../PROJECT_PLAN.md) · [数据集设计及用法](PHASE2_DATASET.md) · [正式数据](../../datasets/phase2/formal/) · [结果目录](../../results/phase2/)

## 1. 计划调整与代码边界

总计划由八阶段改为七阶段，原姿态基线与专家采集统一在阶段2验收。阶段3为 MLP 离线训练，阶段4为 MLP 闭环和 PID 对比，阶段5为消融与泛化，阶段6为可选轻量 LSTM，阶段7为报告、PPT 与答辩。评分映射、交付、验收和阶段文档规则已同步更新。保留 E01–E07 实验编号、统一 MLP 的 history_len 参数和两类必做消融。未找到旧版 PHASE2_CODEX_PROMPT.md。第一阶段归档保留原样。

实际系统 Ubuntu 20.04.6 LTS，沿用 .venv 内 Python 3.11.16、gym-pybullet-drones 2.1.0、PyBullet 3.2.7、NumPy 2.2.6、SciPy 1.17.1。官方 [DSLPIDControl](../../gym-pybullet-drones/gym_pybullet_drones/control/DSLPIDControl.py) 固定于 e712698a05a80728b06572819dcf044596707754，保留 [MIT 许可证](../../gym-pybullet-drones/LICENSE)。未修改官方仓库、升级依赖或引入新框架。

| 文件或目录 | 用途 |
|---|---|
| [PROJECT_PLAN.md](../../PROJECT_PLAN.md) | 七阶段计划和阶段2验收条件 |
| [pid_controller.py](../../attitude_learning/pid_controller.py) | 官方姿态内环适配、标签诊断、公共推力和共享混控 |
| [flight.py](../../attitude_learning/flight.py) | 单机仿真、动作前后采样、异常检测、跟随相机 |
| [demo.py](../../attitude_learning/demo.py) | 动作演示、分段误差检查与响应图 |
| [commands.py](../../attitude_learning/commands.py) | 五类激励及确定性参考重建 |
| [collect_data.py](../../attitude_learning/collect_data.py) | 新建数据集、保存每条轨迹、从完整边界续采 |
| [dataset.py](../../attitude_learning/dataset.py) | 数据读取、完整性与标签重放、划分、统计及绘图 |
| [test_phase2.py](../../tests/test_phase2.py) | 仿真复现、错位检测、混控、历史窗口和官方局部量比对 |
| [datasets/phase2/](../../datasets/phase2/) | pilot 与 formal 分离，分别保存原始 NPZ、参数、哈希和索引 |
| [results/phase2/](../../results/phase2/) | 实际控制台日志、GUI 窗口信息、演示数组、图和复核记录 |

阶段文档统一保存在 docs/phase2/。docs/PHASE2_STATUS.md 和 docs/PHASE2_DATASET.md 是指向这两份文件的相对符号链接，避免维护两套正文。

## 2. 控制器与演示结果

- 绕开会重算 Roll 和 Pitch 的位置外环。将目标 RPY 按 PyBullet 的外禀 xyz 约定构成旋转，再转换成官方内环要求的内禀 XYZ。逐步调用官方第 212–259 行的 _dslPIDAttitudeControl，仿真实际接收其返回的 RPM。未改 P、I、D 参数。每次新轨迹从静止起步，首帧差分使用实测初始姿态。
- 物理和控制均为 240 Hz，一个控制周期恰好走一个物理步。阶段1示例为 48 Hz 控制、240 Hz 物理。本阶段选择相同的物理和控制频率，以便逐步观察差分、接触和动作，未比较频率优劣。
- 从 2 m 高度起步。公共转速为 sqrt(mg/(4 KF c))，c = max(0.7, cos(roll) cos(pitch))，再按官方公式换算为公共 PWM。该策略补偿推力的垂直分量，分母设置下限。无位置或高度反馈，允许平移和小幅高度漂移。GUI 仅移动相机跟随，飞行中不改写姿态或重置状态。
- 后续网络可复用 common_pwm 和 mix。共享轴限幅 ±3200、官方 CF2X 矩阵、电机 PWM 范围 20000–65535 及环境 RPM 限幅。PID 的输出与共享执行路径逐帧交叉核对。校验通过后才保留数据供后续阶段使用。

**演示判据**　9 个连续段，每段 1 秒，初始水平，指令之间回零。每段最后 0.2 秒内所有轴的最大绝对误差不超过 1°，无接触、异常或提前终止。此判据只检查短时功能，不等同于正式调节时间或闭环稳定性证明。

| 指令段（°） | 段末实测 Roll / Pitch / Yaw（°） | 末 0.2 秒最大误差（°） |
|---|---|---:|
| Roll +10 | 9.9911 / 0 / 0 | 0.03597 |
| Pitch −9 | 0 / −8.9921 / 0 | 0.03195 |
| Yaw +18 | 0 / 0 / 18.0188 | 0.01880 |
| 组合 −8 / +7 / −14 | −7.9905 / 6.9964 / −14.0126 | 0.04222 |
| 最终回平 | −0.0074 / 0.0054 / −0.0008 | 0.02996 |

[Headless 日志](../../results/phase2/headless.log)和 [GUI 日志](../../results/phase2/gui.log)均通过 2,160 个控制步，时长各 9 秒，最低高度 2.000000 m。两份演示 NPZ 所有数组逐项相同。GUI 创建了 NVIDIA RTX 4060 Laptop 的 GL 3.3 上下文，并在 X11 上检测到 [1024×768 的真实窗口](../../results/phase2/gui-window.log)。[无界面曲线](../../results/phase2/headless/response.png)与 GUI 曲线使用各自原始日志绘制。

![GUI 姿态响应](../../results/phase2/gui/response.png)

## 3. 采集、处理与异常说明

[试采质量报告](../../datasets/phase2/pilot/index/quality.json)覆盖五类激励各 3 条，共 10,980 帧。549 帧出现三轴指令限幅，电机未饱和，四个误差区间均有覆盖，状态、历史和动作对齐检查通过后才启动正式采集。

正式批次使用独立种子。第一次采集进程在写完 ID 0–182 后退出，工具返回 143，未查明具体信号来源。保留[首段日志](../../results/phase2/formal.log)和[原采集器快照](../../results/phase2/initial_collect_data.py.txt)。新增续采入口，校验原始文件哈希、固定提交、依赖、激励参数和控制相关源码后，从 ID 183 新建轨迹。第二次会话中断时已写完 ID 296。再次核验后补齐 297–299。两次均无残缺 NPZ，未将部分轨迹拼接为完整轨迹。参见[第一次续采](../../results/phase2/resume.log)和[最终续采](../../results/phase2/resume_final.log)。中断时未落盘的控制周期不计入样本。

config.json 中的 collect_data.py 哈希对应首段快照，续采脚本哈希记录在两份续采日志中。控制器、物理步进、指令和采样定义保持一致。使用更新后的采集程序在临时目录[重新采集前五条](../../results/phase2/reproduce.log)，五类各一条，全部数组与原始文件逐项一致。

| 划分 | 轨迹数 | 样本数 |
|---|---:|---:|
| 训练集 | 240 | 175,680 |
| 验证集 | 30 | 21,960 |
| 测试集 | 30 | 21,960 |
| 合计 | 300 | 219,600 |

每类 60 条，包含初始镇定、单轴阶跃、多轴阶跃、三轴正弦、随机多轴插值。9 维输入为当前姿态、世界角速度、目标姿态。标签为限幅后的三轴 PWM 增量。按完整轨迹分层划分，另有训练集 25% 与 50% 的嵌套子集。[覆盖核查](../../results/phase2/coverage.log)显示 300 条完整特征序列均不同。

全量检查发现 9,614 帧（4.38%）至少一轴限幅，全部保留。无电机或环境转速裁剪，无非有限数、接触、越界或异常终止。所有标签重放对官方转速的最大差为 1.82×10⁻¹¹ RPM。详细分布、字段、时序、索引及局限见[数据集说明](PHASE2_DATASET.md)。

## 4. 运行命令

以下为本次使用的核心命令。原始输出目录已存在，重跑时使用新目录名。示例和采集程序拒绝覆盖旧目录，检查程序也要求新输出目录。仅复核时使用本节最后的命令。

```bash
cd /home/yanzu/桌面/创新实践大类
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python -u -m attitude_learning.demo results/phase2/headless
timeout 60 .venv/bin/python -u -m attitude_learning.demo results/phase2/gui --gui
.venv/bin/python -u -m attitude_learning.collect_data datasets/phase2/pilot --per-kind 3 --seed 21000
.venv/bin/python -m attitude_learning.dataset datasets/phase2/pilot results/phase2/pilot_check
.venv/bin/python -m attitude_learning.dataset datasets/phase2/pilot datasets/phase2/pilot/index
.venv/bin/python -u -m attitude_learning.collect_data datasets/phase2/formal --per-kind 60 --seed 42000
# 仅在中断后且原采集进程已停止时使用，本次使用两次
.venv/bin/python -u -m attitude_learning.collect_data datasets/phase2/formal --resume
.venv/bin/python -m attitude_learning.dataset datasets/phase2/formal datasets/phase2/formal/index --split-seed 20261214
```

仅复核已保存数据，从项目根目录执行。需要先清除 PYTHONPATH 和 PYTHONHOME，沿用上述 Matplotlib 设置。

```bash
.venv/bin/python -m pytest -q tests/test_phase2.py
out=$(mktemp -d)
.venv/bin/python -m attitude_learning.dataset datasets/phase2/formal "$out/index" --split-seed 20261214
diff datasets/phase2/formal/index/splits.json "$out/index/splits.json"
diff datasets/phase2/formal/index/quality.json "$out/index/quality.json"
```

## 5. 验收表

| ID | 结果 | 验收依据 |
|---|---|---|
| P2-01 | 通过 | 总计划第 1、3、5、8 节已同步，七阶段表与评分映射一致 |
| P2-02 | 通过 | 直接调用官方内环，独立三轴、组合、回平实测，官方增益未变 |
| P2-03 | 通过 | GUI 和 DIRECT 各 9 秒，通过所有分段误差和接触检查 |
| P2-04 | 通过 | [试采日志](../../results/phase2/pilot.log)、[正式清单](../../datasets/phase2/formal/runs.jsonl)，五类自动采集 |
| P2-05 | 通过 | [正式审计](../../results/phase2/formal_check.log)，全量重放与官方局部量抽检。故意错移一帧的 6 项反例均被检出 |
| P2-06 | 通过 | [质量统计](../../datasets/phase2/formal/index/quality.json)、[分布图](../../datasets/phase2/formal/index/distribution.png)、[分层索引](../../datasets/phase2/formal/index/splits.json)，完整轨迹互斥 |
| P2-07 | 通过 | 验证长度 1、3、5、10 的历史窗口和训练子集嵌套，时序数据可读取 |
| P2-08 | 通过 | 代码、原始轨迹、配置、图、运行记录、文档与[测试日志](../../results/phase2/tests_final.log)齐备，15 项测试通过 |

上游 pkg_resources 弃用及 Gymnasium Box 边界精度转换产生 11 条测试警告。当前验收无阻塞。

## 6. 第三阶段建议

先在 train 轨迹上拟合归一化参数，用统一 MLP 的 history_len=1 开始，按验证集选模型并保存参数与特征顺序。除总体误差外，单列大误差和限幅样本的三轴预测误差，避免零附近的高频样本掩盖问题。测试集保留到模型确定后使用。阶段4再按相同公共推力、频率、起始状态与限幅验证闭环。当前数据不包含电机真实饱和工况，且瞬时输入缺少 PID 积分与前一姿态，不据此保证闭环性能。阶段3尚未开始。
