# 最终实验成果

**第一次看项目，先读[核心结果](team_delivery/KEY_RESULTS.md)，再看[20 张精选图解](team_delivery/figures_selected/FIGURE_GUIDE.md)。** 写报告、做 PPT 和准备答辩所需的资料都在本文件夹内，无需安装 Python。

克隆后可双击 `team_delivery/figures_selected/index.html` 离线浏览图册。要把数据复制到报告里，请打开 [Excel 工作簿](team_delivery/EXPERIMENT_RESULTS.xlsx) 的第 16 张表，第 17 张表列出数据来源。

| 用途 | 资料 |
|---|---|
| 写报告、准备 PPT | [组员目录](team_delivery/README.md) · [离线图册](team_delivery/figures_selected/index.html) · [精选图与图注](team_delivery/figures_selected/FIGURE_GUIDE.md) |
| 查统计数据 | [Excel 工作簿](team_delivery/EXPERIMENT_RESULTS.xlsx) · [CSV 说明](team_delivery/tables/README.md) |
| 查完整实验 | [项目总结](PROJECT_SUMMARY.md) · [14 组实验索引](experiment_archive/EXPERIMENT_INDEX.md) · [归档检查](experiment_archive/ARCHIVE_CHECK.md) |
| 准备答辩 | [案例分析](experiment_archive/11_failure_cases/README.md) · [45 问](experiment_archive/12_defense_demo/DEFENSE_QA.md) · [运行演示](experiment_archive/12_defense_demo/DEMO_GUIDE.md) |

## PyTorch 和 PyBullet 的分工

1. 采集时，官方 PID 在 gym-pybullet-drones 提供的 CF2X 环境中控制飞机。PyBullet 根据电机指令推进物理仿真，项目记录了 300 条轨迹、219600 帧。
2. 训练时，PyTorch 在 CPU 上读取已保存的样本，用监督学习训练 MLP 和 LSTM。每个批次都从数据集取样，无需实时推进仿真。
3. 验证时，训练好的网络根据当前观测给出混控前三轴增量。经限幅、公共推力和电机混控后，四路转速送回仿真环境。PyBullet 算出下一步状态，网络再据此决策，控制频率为 240 Hz。

如需运行仿真演示，请保留完整仓库，按仓库根目录 README.md 配置环境。部分原始轨迹只保存在实验机上，不影响查阅成果。
