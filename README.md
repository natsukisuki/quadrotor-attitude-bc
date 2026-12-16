# 基于行为克隆的四旋翼姿态控制

本项目使用 PyTorch 训练 MLP 和 LSTM，让网络模仿官方 PID 的姿态内环。gym-pybullet-drones 提供 CF2X 机型、控制接口和专家控制器，PyBullet 负责采集专家轨迹与验证闭环响应时的物理仿真。

## 组员从[最终实验成果](最终实验成果/README.md)开始

**只看结果和做报告，无需安装 Python。** 可以在 GitHub 直接阅读 Markdown，或用 Git 克隆仓库后在本地打开 Excel 和图册。已有本地仓库的组员可以在项目根目录执行 `git pull --ff-only` 获取更新。

| 需要什么 | 直接打开 |
|---|---|
| 快速了解结论 | [核心结果](最终实验成果/team_delivery/KEY_RESULTS.md) · [技术总结](最终实验成果/PROJECT_SUMMARY.md) |
| 取图与复制图注 | [20 张精选图解](最终实验成果/team_delivery/figures_selected/FIGURE_GUIDE.md) · [完整实验索引](最终实验成果/experiment_archive/EXPERIMENT_INDEX.md) |
| 查数据与自绘 | [Excel 工作簿](最终实验成果/team_delivery/EXPERIMENT_RESULTS.xlsx) · [核心数据 CSV](最终实验成果/team_delivery/tables/16_最终核心结果.csv) · [统计口径](最终实验成果/team_delivery/tables/README.md) |
| 准备答辩 | [失败与对照案例](最终实验成果/experiment_archive/11_failure_cases/README.md) · [45 问](最终实验成果/experiment_archive/12_defense_demo/DEFENSE_QA.md) · [演示操作卡](最终实验成果/experiment_archive/12_defense_demo/DEMO_GUIDE.md) |
| 全部资料 | [最终实验成果导航](最终实验成果/README.md) · [组员资料](最终实验成果/team_delivery/README.md) · [完整归档](最终实验成果/experiment_archive/README.md) |

克隆后可双击 `最终实验成果/team_delivery/figures_selected/index.html` 离线浏览精选图。工作簿第 16 表是核心结果，第 17 表列出数据来源。

## 实验要点

正式专家集共 300 条轨迹，219600 帧。每帧输入当前姿态、世界角速度和目标姿态。模型学习混控前、轴限幅后的三轴控制增量 u（ΔPWM），随后通过公共推力和混控转换为四电机转速。

常规测试中，PID 和基础 MLP 分别为 4.60970°、4.62083°，均达标 29/30。LSTM-25 种子 20261216 微调后，动作 RMSE 从 43.36 降至 38.40 ΔPWM，但工况 5022、5023 都从成功变为提前越界。

![相同种子微调前后的离线误差、泛化达标数与强扰动恢复数](最终实验成果/experiment_archive/10_model_comparison/figures/F10-04.png)

## 可选的仿真演示

在 Linux x86_64、Python 3.11 环境下，从 Git 克隆所得的仓库根目录执行。首次安装需要联网，已配置好本项目 `.venv` 时可跳过安装步骤。

```bash
unset PYTHONPATH PYTHONHOME
python3.11 -m venv .venv
.venv/bin/python -m pip install -r docs/phase1/phase1_requirements.txt
.venv/bin/python -m pip check
```

先无界面验证，再在带有 X11、OpenGL 和 xdpyinfo 的桌面启动图形窗口。

```bash
bash 最终实验成果/experiment_archive/12_defense_demo/demo.sh mlp multi headless
bash 最终实验成果/experiment_archive/12_defense_demo/demo.sh mlp multi
```

演示使用已有权重和测试工况配置，保持 240 Hz，不训练模型。请保留 Git 元数据与仓库内的上游源码目录，入口会核验其版本。更多控制器和动作见[演示操作卡](最终实验成果/experiment_archive/12_defense_demo/DEMO_GUIDE.md)。

## 仓库包含哪些数据

- 成果目录、统计表、图、代码、模型权重、测试工况说明和数据划分随仓库提供。组员目录和完整归档分别位于 `最终实验成果/team_delivery/` 和 `最终实验成果/experiment_archive/`。
- 按项目原有规则，虚拟环境、`datasets/**/ep_*.npz` 和第五、六阶段及补充阶段 `runs/` 下的大批轨迹 NPZ 不随 Git 分发。查看成果和运行上述演示不需要这些轨迹。
- 从原始数组重算全部统计、重绘全套图或复核原始轨迹时，需按[原始文件校验表](最终实验成果/experiment_archive/01_environment/SHA256.csv)恢复对应文件。当前训练已暂停。
