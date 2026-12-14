# 第一阶段验收记录

项目《基于行为克隆的四旋翼无人机姿态控制与闭环性能研究》 · 2026-12-13 · Ubuntu 20.04.6 LTS x86_64

**P1-01 至 P1-07 全部通过。** 本阶段完成环境、官方位置飞行示例与源码分析。尚未开始独立姿态控制、专家数据集、神经网络训练或闭环对比。

## 验收证据

| ID | 结果 | 依据 |
|---|---|---|
| P1-01 | 通过 | [主机检查](../../results/phase1/host.log)、[上游记录](../../results/phase1/upstream.log)。工作区根目录的 git status 返回非仓库，原计划文件保留。新克隆 MIT 仓库固定到 `e712698a05a80728b06572819dcf044596707754`，上游工作树干净。 |
| P1-02 | 通过 | [安装日志](../../results/phase1/install.log)、[导入路径及版本](../../results/phase1/environment.log)、[pip check](../../results/phase1/pip-check.log)。无已报告的依赖冲突，检查退出 0。 |
| P1-03 | 通过 | CPU 版 torch 2.8.0+cpu。对 [1,−2,3] 求平方和得 14，梯度 [2,−4,6]，结果有限且符合解析值。 |
| P1-04 | 通过 | [DIRECT 控制台](../../results/phase1/headless/run.log)、[数组核验](../../results/phase1/headless/verification.log)。官方单机示例 144 个控制周期，物理计数 5 至 720，全部数组有限。 |
| P1-05 | 通过 | [GUI 控制台](../../results/phase1/gui/run.log)、[X11 窗口记录](../../results/phase1/gui/window.log)、[数组核验](../../results/phase1/gui/verification.log)。真实桌面 DISPLAY=:0，创建 GL 3.3 直接渲染上下文，NVIDIA GeForce RTX 4060 Laptop GPU，检测到 1024×768 的 Bullet Physics ExampleBrowser 窗口，正常步进与退出。依据窗口和进程记录验收，未做人工逐帧画面评价。 |
| P1-06 | 通过 | [源码分析](PHASE1_SOURCE_ANALYSIS.md) 覆盖状态、坐标、串级控制、混控、时序及未来接入点。另实测两次 reset 与一次非零初始姿态的物理步进，确认世界系角速度。 |
| P1-07 | 通过 | [复现说明](PHASE1_ENVIRONMENT.md)、[安装清单](phase1_requirements.txt)、[原始快照](../../results/phase1/freeze.txt)。同一主机全新临时 venv 复装，pip freeze --all 逐行一致，pip check 和环境脚本复测通过，见[重建日志](../../results/phase1/rebuild.log)。两种官方飞行示例运行于工作区 .venv。 |

## 两次官方运行

| 项目 | headless | GUI |
|---|---:|---:|
| 示例退出码 | 0 | 0 |
| 模拟时长 | 3 s | 3 s |
| 控制周期 / 物理步 | 144 / 720 | 144 / 720 |
| 最后 render 打印的墙钟时间 | 0.4 s | 3.7 s |
| 首个已施加动作 | 4 个零 | 4 个零 |
| 后续已施加 RPM 最小值 | 12709.029459 | 12709.029459 |
| 后续已施加 RPM 最大值 | 17105.340185 | 17105.340185 |
| 末位置 (m) | (−0.31113749, −0.31132882, 0.10111371) | (−0.31113749, −0.31132882, 0.10111371) |

均为 CF2X、Physics.PYB，控制频率 48 Hz、物理频率 240 Hz。两次日志的时间数组形状为 (1,144)，状态为 (1,16,144)，目标参考为 (1,12,144)，均通过全数组有限性检查。两份官方 .npy 文件的 SHA-256 相同，见[完整性记录](../../results/phase1/integrity.log)。保留每次运行的 CSV。墙钟时间取自最后一次 render，不能当作整个进程耗时或性能基准。该短时检查不评价完整圆轨迹、独立姿态跟踪或稳定性。

## 实际命令

在项目根目录执行。初检还用了 `pwd`、`ls -la`、`git status --short --branch`、`conda env list`、`python3 -VV`、`df -h .` 等。首轮安装与验证的核心命令如下，已有目录复跑请使用[环境文档](PHASE1_ENVIRONMENT.md)顶部的命令。

```bash
git clone https://github.com/learnsyslab/gym-pybullet-drones.git gym-pybullet-drones
~/miniconda3/envs/mujoco/bin/python -m venv .venv
git -C gym-pybullet-drones switch --detach e712698a05a80728b06572819dcf044596707754
unset PYTHONPATH PYTHONHOME
.venv/bin/python -m pip install --progress-bar off --timeout 90 --index-url https://pypi.org/simple \
  'https://download.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl' \
  'stable-baselines3==2.8.0' 'numpy==2.2.6' 'gymnasium==1.2.3' 'pybullet==3.2.7' -e ./gym-pybullet-drones
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python -m pip check
.venv/bin/python -m pip freeze --all
.venv/bin/python -u scripts/check_environment.py
.venv/bin/python gym-pybullet-drones/gym_pybullet_drones/examples/pid.py --help
bash -n scripts/run_phase1_pid.sh
bash scripts/run_phase1_pid.sh headless results/phase1/headless
bash scripts/run_phase1_pid.sh gui results/phase1/gui
```

[官方帮助输出](../../results/phase1/pid-help.log)与两份 run.log 中的原始命令可供核对。GUI 运行期间使用 `xwininfo -root -tree` 过滤 Bullet 窗口。运行脚本用新目录隔离输出，已有 `headless` 和 `gui` 目录不会被覆盖。

## 问题与边界

- 初次克隆因沙箱网络连接失败，经授权重试成功。已隔离终端继承的 PYTHONPATH。上游声明的 stable-baselines3 随依赖安装，未用于算法或训练。未更改系统 Python、官方代码或原计划，未使用 sudo，未提交 Git。
- Gymnasium 提示 Box 边界转 float32，实际状态为 float64。headless 的文字渲染警告符合所选模式。当前无阻塞，无需手动补测。
- 下一阶段建议先锁定姿态坐标约定与公共推力策略，验证绕开位置外环后的目标传递、首帧差分与偏航环绕，再验收独立三轴基线。等待单独启动。
