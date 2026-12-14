# 官方 PID 示例与仿真接口分析

分析对象为 [gym-pybullet-drones 2.1.0](https://github.com/learnsyslab/gym-pybullet-drones/tree/e712698a05a80728b06572819dcf044596707754)，commit `e712698a05a80728b06572819dcf044596707754`，MIT。下文行号相对工作区 `gym-pybullet-drones/gym_pybullet_drones/` 下的源文件。分析限于本次的 Crazyflie 2.0 X 构型（CF2X）、`CtrlAviary` 和 `Physics.PYB`。

**结论**　当前示例验证了位置参考、串级 PID、四电机 RPM 和 PyBullet 的闭环。直接向 `computeControl()` 传入期望滚转和俯仰无法独立指定这两轴。后续需要明确姿态目标到内环的入口、角度约定及混控前标签，不能把本次示例日志直接用作行为克隆训练对。

## 1. 示例执行与仿真生命周期

| 源码 | 实际执行流程 |
|---|---|
| [examples/pid.py](../../gym-pybullet-drones/gym_pybullet_drones/examples/pid.py) 35–77、100–128、180–198 | 命令行进入 `run()`。默认 3 机，本次显式 1 机。初始位置约 (0,0,0.1) m，RPY 为零，参考为半径 0.3 m、周期 10 s 的水平圆，Z 固定为初始高度。创建环境、Logger 及每机独立的 DSLPIDControl。 |
| [envs/CtrlAviary.py](../../gym-pybullet-drones/gym_pybullet_drones/envs/CtrlAviary.py) 12–70 和 [envs/BaseAviary.py](../../gym-pybullet-drones/gym_pybullet_drones/envs/BaseAviary.py) 73–216、451–505 | 校验频率整除，解析 URDF，计算悬停转速与转速上限。连接 GUI 或 DIRECT，设置初始位姿和空间。`_housekeeping()` 清零计数与动作，重力沿世界 −Z，禁用实时物理，设置固定物理步长，加载地面、飞行器与可选障碍物。构造末尾已同步状态。 |
| BaseAviary 220–255 | 公开的 `reset(seed=None, options=None)` 调用父类设置随机源，执行 `p.resetSimulation`，重新建场、刷新状态并返回 `(initial_obs, initial_info)`。官方 pid.py 未额外调用 reset。本次检查脚本单独验证了 reset，环境不会重置外部 PID。 |
| pid.py 129–167，BaseAviary 259–383 | 初始动作为全零。每轮先 `env.step(action)`，再对每机用返回的观测计算下一动作，随后前移航点、记录、打印。GUI 另调用 `utils/utils.py::sync` 协调墙钟。 |
| BaseAviary 339–383、679–711 | 未开启调试滑块时，先预处理 RPM。同一动作保持 5 个物理子步，每子步调用 `_physics` 和 `p.stepSimulation`，保存实际限幅动作，更新运动学与观测。物理计数器每次增加 5。 |
| CtrlAviary 144–200，BaseAviary 387–421，pid.py 169–178 | 返回 `(obs, -1, False, False, {"answer": 42})`。终止和截断均为占位值，示例由固定循环长度结束。关闭时断开连接，再由 Logger 保存数组和 CSV。本次关闭绘图。 |

本次物理频率 240 Hz、控制频率 48 Hz，控制周期 Δt = 1/48 s。示例显式覆盖了 CtrlAviary 自身的 240 Hz 控制默认值。3 秒对应 144 次 step 和 720 次物理步进。控制器得到的时间步长为 Δt。模拟时间独立于终端打印的墙钟耗时。

## 2. 观测、动作和坐标

公开入口为 `env.observation_space`、`env.action_space`、`reset`、`step`、`close`。CtrlAviary 74–140 内的 `_observationSpace`、`_computeObs`、`_actionSpace`、`_preprocessAction` 及 BaseAviary 509–519、541–561 的状态拼接函数均为内部实现。以实际数组为准，部分旧注释仍提到字典和整数。

| `obs[j]` 切片 | 变量 | 来源及含义 |
|---|---|---|
| 0:3 | x, y, z | `getBasePositionAndOrientation`，世界位置 m，+Z 向上 |
| 3:7 | qx, qy, qz, qw | 同上，四元数标量在末，R 把机体系向量旋转到世界系 |
| 7:10 | roll, pitch, yaw | `getEulerFromQuaternion`，rad，常规非奇异姿态下 R = Rz(yaw) Ry(pitch) Rx(roll) |
| 10:13 | vx, vy, vz | `getBaseVelocity` 第一项，世界系 m/s |
| 13:16 | ωx, ωy, ωz | 同一调用第二项，世界系角速度 rad/s。机体系为 Rᵀω，两者通常都不等于欧拉角导数 |
| 16:20 | rpm0…rpm3 | `last_clipped_action`，刚完成的步进实际使用的四个转速指令，单位转/分，无电机测速反馈 |

N 架无人机对应观测 `(N,20)` 与动作 `(N,4)`，单机仍需保留首维。动作按电机顺序直接给 RPM，无归一化。两个 Gymnasium Box 均声明 float32，本次观测实际为 float64。位置 Z 声明下界 0，四元数各分量界 ±1，RPY 各界 ±π，速度无界，RPM 界为 0 到 MAX_RPM。空间声明不保证所有状态都被裁剪。终端 `render()` 第 411 行把角度显示为度，角速度仍为 rad/s。

**坐标实测**　[检查脚本](../../scripts/check_environment.py) 在 DIRECT 下设置非零姿态 (0.2,−0.3,0.7) rad，验证 PyBullet 姿态矩阵与 SciPy 小写 `xyz` 一致。为单独核对坐标，将控制与物理频率均设为 240 Hz，给基座初始角速度后用零 RPM 走一个物理步。用旋转向量比较 ΔR/Δt，见[实测日志](../../results/phase1/environment.log)。

| 量 | rad/s |
|---|---|
| 观测 13:16 | (0.99994340, 0.39898510, −0.20021736) |
| 世界系 rotvec(R₁ R₀ᵀ)/Δt | (0.99994340, 0.39898510, −0.20021736) |
| 机体系 rotvec(R₀ᵀ R₁)/Δt | (0.91702527, −0.43025580, −0.41606191) |

本机世界系分量误差在 1e−6 rad/s 内。该结果也符合 [Bullet 的 getBaseOmega 说明](https://github.com/bulletphysics/bullet3/blob/master/src/BulletDynamics/Featherstone/btMultiBody.h#L191)。该链接用于交叉核对，未将外部 master 当作已安装 wheel 的精确源码版本。一次步进的坐标检查不用于评估 PID 跟踪性能。

## 3. 从状态进入串级控制器

[control/BaseControl.py](../../gym-pybullet-drones/gym_pybullet_drones/control/BaseControl.py) 32–51、55–93 从 URDF 读取质量、KF、KM，设置 GRAVITY = mg。`computeControlFromState(control_timestep, state, target_pos, target_rpy, target_vel, target_rpy_rates)` 对单机 20 维状态取位置、四元数、线速度、角速度。后三个目标参数默认各为全零向量。

[control/DSLPIDControl.py](../../gym-pybullet-drones/gym_pybullet_drones/control/DSLPIDControl.py) 19–78、82–145 支持 CF2X 和 CF2P。调用关系如下，dt 代表 control_timestep。

```text
computeControl(dt, cur_pos, cur_quat, cur_vel, cur_ang_vel,
               target_pos, target_rpy, target_vel, target_rpy_rates)
  ├─ _dslPIDPositionControl(dt, cur_pos, cur_quat, cur_vel,
  │                         target_pos, target_rpy, target_vel)
  │    → thrust, computed_target_rpy, pos_e
  └─ _dslPIDAttitudeControl(dt, thrust, cur_quat,
                            computed_target_rpy, target_rpy_rates)
       → rpm
返回 rpm (4,), pos_e (3,), computed_target_rpy[2] - cur_rpy[2]
```

每次公开调用增加 control_counter。reset 将其和 last_rpy、integral_pos_e、integral_rpy_e 置零。last_pos_e 与 last_rpy_e 也置零，但下述控制律没有读取它们。传入的 cur_ang_vel 未参与内环计算。

### 3.1 位置外环与公共推力

DSLPIDControl 149–208。下式的乘法 ⊙ 为逐轴乘法。

```text
ep = target_pos − cur_pos                   ev = target_vel − cur_vel
Ip = clip(Ip + ep Δt, ±[2, 2, 0.15])
F  = [0.4,0.4,1.25] ⊙ ep + [0.05,0.05,0.05] ⊙ Ip
     + [0.2,0.2,0.5] ⊙ ev + [0,0,mg]
f  = max(0, F · R[:,2])
b  = (sqrt(f / (4 KF)) − 4070.3) / 0.2685
```

F 是世界系期望合力，f 是投影到当前机体 Z 轴的非负力。代码返回的 `thrust` 即 b，已反算为每个电机共同的 PWM 基值。F 的方向给出目标 Z 轴，外部 `target_rpy` **只读取索引 2** 构造水平航向向量 c。随后按 normalize(z×c) 得到 y，再按 y×z 得到 x，三列形成目标矩阵 Rd。若 F 为零或叉积退化，归一化处没有显式零范数保护。这里只指出源码边界，本次未观察到非有限数。

外环以 SciPy `as_euler('XYZ')` 输出目标，内环以同样的 `from_euler('XYZ')` 重建。根据 [SciPy 旋转约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_euler.html)，大写为内禀旋转，小写为外禀旋转。配对转换能恢复 Rd，但多轴目标直接把 PyBullet RPY 数值喂给大写 XYZ 可能改变目标矩阵。内环第 242–244 行虽将四元数解包变量命名为 w,x,y,z，却按原顺序送回 SciPy，没有实际重新排列。

### 3.2 姿态内环与三轴标签

DSLPIDControl 212–259。角度误差从旋转矩阵提取，D 项使用当前与历史欧拉角的差分。

```text
E  = Rdᵀ R − Rᵀ Rd
eR = [E[2,1], E[0,2], E[1,0]]              # 无 1/2 系数
ed = target_rpy_rates − (cur_rpy − last_rpy) / Δt
last_rpy ← cur_rpy
IR ← clip(IR − eR Δt, ±[1, 1, 1500])
u_raw = −Kp ⊙ eR + Kd ⊙ ed + Ki ⊙ IR
u = clip(u_raw, −3200, 3200)
```

| 通道 | Kp | Kd | Ki | 积分限制 |
|---|---:|---:|---:|---:|
| Roll | 70000 | 20000 | 0 | ±1 |
| Pitch | 70000 | 20000 | 0 | ±1 |
| Yaw | 60000 | 12000 | 500 | ±1500 |

滚转、俯仰的积分状态虽更新，默认增益为零。偏航积分影响动作。目标角速度默认零，以欧拉角速率参考进入 D 项。重置后 last_rpy 为零，非零初始姿态可能造成首帧差分尖峰。旋转矩阵项避免直接相减欧拉角，但差分和公开返回的 yaw 误差都没有显式环绕处理，跨 ±π 时需单独检查。返回的 yaw 差还涉及两种欧拉角约定，不宜直接用作多轴实验指标。

### 3.3 混控、限幅和物理输入

DSLPIDControl 37–60、253–259 给出本次 CF2X 的混控矩阵。行对应电机 0 至 3，列对应 Roll、Pitch、Yaw。

```text
M = [ −0.5  −0.5  −1 ]
    [ −0.5   0.5   1 ]
    [  0.5   0.5  −1 ]
    [  0.5  −0.5   1 ]

pwm = clip(b + M u, 20000, 65535)
rpm = 0.2685 pwm + 4070.3
applied_rpm = clip(rpm, 0, MAX_RPM)
```

1. `target_torques` 位于混控前，按轴限制到 ±3200，数值按 PWM 增量参与运算，**不能标为 N·m**。公开 API 只返回最终 RPM 和两个误差信息。
2. 每个电机独立裁剪 PWM，换算为浮点转速范围 [9440.3, 21666.4475] RPM。任一电机裁剪都可能改变三轴共同产生的效果。源码使用积分限幅，未见根据电机饱和误差回算积分的逻辑。
3. CtrlAviary 第 140 行另外裁剪 RPM。[assets/cf2x.urdf](../../gym-pybullet-drones/gym_pybullet_drones/assets/cf2x.urdf) 给出 m=0.027 kg，KF=3.16×10⁻¹⁰，KM=7.94×10⁻¹²，推重比 2.25。BaseAviary 117–119 给出悬停值 sqrt(mg/(4 KF)) ≈ 14468.43 RPM，MAX_RPM ≈ 21702.64 RPM。环境允许示例首步的零动作，PID 自身最低输出高于零。
4. 在 PYB 模式，BaseAviary 693–711 将各电机 KF·rpm² 沿对应局部 Z 轴施力，滚转和俯仰由施力位置形成。偏航使用 KM·(−rpm₀²+rpm₁²−rpm₂²+rpm₃²) 施加局部力矩。应分别记录三轴指令限幅、电机 PWM 饱和及环境裁剪。

## 4. 本次日志的时间关系

[utils/Logger.py](../../gym-pybullet-drones/gym_pybullet_drones/utils/Logger.py) 103–127、142–201 与 pid.py 130–160 必须一起读。

- `save-flight-*.npy` 实际由 `np.savez` 写入。`states` 顺序为位置、线速度、RPY、世界角速度、已施加 RPM，列切片依次为 0:3、3:6、6:9、9:12、12:16，另有机号和时间维。四元数被舍去。CSV 的 rr/pr/yar 是欧拉差分，wx/wy/wz 是观测角速度。PWM CSV 由 RPM 反算，首帧零 RPM 的反算值不能当作 PID 输出。
- 第 i 轮对上轮动作步进，得到物理时刻 (i+1)Δt 的状态，记录时间却为 iΔt。新算出的 RPM 到下一轮才施加，最后一次计算没有后续步进。3 秒日志末标签为 143/48 s，最后状态对应 3 s。
- 示例先增加航点索引再写 `controls`，内容是下一航点位置、初始 RPY、6 个零，顺序也与 Logger 的建议注释有差异。它没有保存本轮实际使用的混控前三轴量。首帧是零 RPM，后续有效 RPM 的核验来自 `states`。

## 5. 后续阶段接口建议（本轮未实现）

| 阶段 | 建议与约束 |
|---|---|
| 2 独立姿态基线 | 在项目侧封装 `(dt, cur_quat, target_rpy, target_rpy_rates, base_pwm)`，由单独共享的总推力策略提供 base_pwm。绕开重算姿态的外环，将约定的目标先转成 Rd 再按内环约定表达。先与官方私有方法比对相同输入、相同历史下的 RPM，明确首帧、环绕、有限时长和终止策略。每回合分别重置环境与控制器。 |
| 3 专家数据 | 建议在第 256 行之后、257 行之前保留限幅后 u，另存裁剪前 u_raw 供诊断。因局部变量不对外返回，需要在项目侧保留可对照的等价计算与共享混控。禁止从饱和后的 RPM 反推唯一标签。先取动作前状态和当期目标，计算一次专家动作并记录，再 step。保留 episode、step、时间、dt、目标速率、上一步姿态、积分、公共 PWM、RPM、限幅标志和初始条件，完整轨迹划分。 |
| 5 学习控制接入 | 在同一位置用网络的三轴反归一化预测替换专家输出，统一经过 ±3200、混控、PWM 和 RPM 限幅。保持公共推力、控制频率、初始条件和动力学相同，不能再让姿态 PID 暗中修正预测。 |

候选 9 维特征为当前 RPY、角速度和目标 RPY。世界系角速度不能直接复现官方欧拉角差分，瞬时输入还缺少积分及历史信息。若目标速率非零需显式定义输入或统一固定为零。以上仅是后续设计依据，本轮无独立姿态基线、数据集或网络实验。
