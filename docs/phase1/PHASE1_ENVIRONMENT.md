# 第一阶段环境与复现

《基于行为克隆的四旋翼无人机姿态控制与闭环性能研究》 · 2026-12-13

## 直接复用本机环境

从项目根目录执行。无需激活 Conda，也无需再次安装。建议在新的终端执行，避免其他项目设置的 Python 路径混入。

```bash
cd /home/yanzu/桌面/创新实践大类
unset PYTHONPATH PYTHONHOME
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/.cache/matplotlib"
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
bash scripts/run_phase1_pid.sh headless
bash scripts/run_phase1_pid.sh gui
```

每次运行默认创建 `results/phase1/<模式>-<日期时间>/`。第二个参数可指定一个新目录，已有目录会被拒绝，防止覆盖。脚本在项目根目录下调用官方入口，保留命令、标准输出和错误、退出码、官方数组与 CSV，再用 `scripts/verify_pid_log.py` 核对计数器及数组。60 秒超时会报告非零退出码。GUI 需要本地图形会话和可用的 OpenGL。Agg 仅用于 Matplotlib，PyBullet GUI 由 `--gui` 单独控制。GUI 验收还需确认窗口或图形上下文，不能只看数组校验。

## 实际环境与选版

| 项目 | 本次实测或选择 |
|---|---|
| 主机 | Ubuntu 20.04.6 LTS，x86_64，Linux 5.15.0-139-generic，glibc 2.31，与目标发行版一致 |
| 初检 | 20 个可用逻辑 CPU，内存 15 GiB，工作区所在卷可用约 164 GiB，DISPLAY=:0 |
| 系统解释器 | /usr/bin/python3 为 3.8.10，pip 20.0.2，未修改 |
| 已有 Conda | 26.7.1，base 3.14.7、airgym 3.8.20、mujoco 3.11.16，初始无已激活环境 |
| 项目解释器 | `.venv/bin/python`，CPython 3.11.16，pip 24.0，setuptools 79.0.1 |
| 官方源码 | [learnsyslab/gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones/tree/e712698a05a80728b06572819dcf044596707754)，2.1.0，MIT，Copyright (c) 2020 Jacopo Panerati |
| 实际提交 | `e712698a05a80728b06572819dcf044596707754`，新克隆目录中以 detached HEAD 固定 |
| 核心包 | pybullet 3.2.7，gymnasium 1.2.3，torch 2.8.0+cpu，numpy 2.2.6，matplotlib 3.11.2，scipy 1.17.1 |
| 其他上游依赖 | transforms3d 0.4.2，control 0.10.2，pytest 9.2.0，stable-baselines3 2.8.0 等，未运行强化学习算法 |

第一阶段初检时工作区根目录没有 Git 仓库。原有 `PROJECT_PLAN.md` 保留在根目录，上游单独位于 `gym-pybullet-drones/`。初始 main 为 `a997b0528a04472111db0d777d17086ab12e8630`，2.2.0 的 Python 约束为 `^3.12`，README 测试平台为 Ubuntu 24.04 等。选用此次 Python 要求提升前的提交，其 [README](../../gym-pybullet-drones/README.md) 示例为 Python 3.10、Ubuntu 22.04，[pyproject.toml](../../gym-pybullet-drones/pyproject.toml) 的 `^3.10` 对应 >=3.10 且 <4。已有 3.11 可用，且实际安装取得了 PyBullet cp311 Linux wheel，无需编译。Ubuntu 20.04 的适用性依据本次实测。

本机仅借用已有 Conda 环境中的 Python 可执行文件来创建 venv，不继承该环境的第三方包，也不调用其中的仿真器。`.venv/pyvenv.cfg` 的 `include-system-site-packages=false`。venv 依赖原解释器路径，若移除该解释器或迁移目录，按下节重建。不要复制或提交虚拟环境。

## 在新工作区重建

第二阶段完成后，项目根目录建立了独立 Git 仓库，已包含 `gym-pybullet-drones/` 源码和许可证。检出整个项目后直接执行下面的环境命令。采集和续采时会核对该目录的 Git 树 `b439cf2312aa88dde1c32b021ea5fe6cbaf22b56` 及工作区状态，匹配后记录表中的上游提交号。第二阶段的 `datasets/phase2/*/ep_*.npz` 轨迹单独保存，复跑依赖这些轨迹的测试前需将它们放回原目录。

```bash
unset PYTHONPATH PYTHONHOME
# 本机实际使用的 Python。其他机器可替换为相同版本的 Python 路径
~/miniconda3/envs/mujoco/bin/python -m venv .venv
.venv/bin/python -m pip install --timeout 90 --index-url https://pypi.org/simple -r docs/phase1/phase1_requirements.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
```

若新机器只有系统 Python 3.8 且已装 Conda，可用 `conda create -n phase1-python python=3.11.16` 后 `conda run -n phase1-python python -m venv .venv` 替代上面的 venv 创建命令。这是备选方式，本机直接用已有解释器。

- [完整快照](../../results/phase1/freeze.txt) 来自 `pip freeze --all`，含可编辑 Git 地址。[安装清单](phase1_requirements.txt) 将该行改成本地 `-e ./gym-pybullet-drones`，因此请从项目根目录安装。PyTorch 使用官方 CPU wheel 直链和 SHA-256，限定 Linux x86_64、CPython 3.11。清单锁定运行环境，构建隔离环境按上游要求解析 poetry-core，首次安装观察到 2.5.0。
- 初次终端继承了其他工程及 ROS 的 `PYTHONPATH`，单独激活 venv 仍能看到外部包。安装、检查和运行时清除该变量，未改用户的 shell 配置。上游通过 `pkg_resources` 读取 URDF，保留实测可用的 setuptools 版本。
- 首次沙箱内克隆提示 `Couldn't connect to server`，通过授权联网重试成功。依赖来自 PyPI 和 download.pytorch.org。未使用 sudo。
- Gymnasium 对 Box 边界从 float64 转 float32 发出警告，实际观测数组为 float64。headless 的 text-only 提示来自 `render()`，详见原日志。本次均未阻止步进。

## 官方入口与结果复核

```bash
pid=gym-pybullet-drones/gym_pybullet_drones/examples/pid.py
.venv/bin/python "$pid" --help
# 单独直接运行上游示例，使用新目录
out=$(mktemp -d)
.venv/bin/python -u "$pid" --drone cf2x --num_drones 1 --physics pyb \
  --gui false --plot false --simulation_freq_hz 240 --control_freq_hz 48 \
  --duration_sec 3 --output_folder "$out"
# 图形桌面可将 --gui false 改为 --gui true
# 复核本次由运行脚本保存的两套证据
.venv/bin/python scripts/verify_pid_log.py results/phase1/headless
.venv/bin/python scripts/verify_pid_log.py results/phase1/gui
```

直接运行上游入口只生成官方数据。校验脚本还需要运行脚本保存的 `run.log`，默认按本次单机、3 秒、48/240 Hz 校验。官方帮助文字中时长写 5 秒，源码常量为 12 秒，本次显式传 3 秒。详细结果见[验收记录](PHASE1_STATUS.md)，字段语义见[源码分析](PHASE1_SOURCE_ANALYSIS.md)。
