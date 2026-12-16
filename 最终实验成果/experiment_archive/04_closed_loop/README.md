# 04　常规闭环

EXP-03。五条来自第四阶段指定示例，三控制器图补入同工况首次微调 LSTM-10。所有响应来自各自状态，不使用专家状态回放。另见 11_failure_cases 的 168 和 194。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)


## F04-01　初始镇定   ·   工况 15

![初始镇定   ·   工况 15](figures/F04-01.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_15.npz，results/phase4/formal/mlp_15.npz`。 [PDF](figures/F04-01.pdf) · [SVG](figures/F04-01.svg)

## F04-02　单轴阶跃   ·   工况 46

![单轴阶跃   ·   工况 46](figures/F04-02.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_46.npz，results/phase4/formal/mlp_46.npz`。 [PDF](figures/F04-02.pdf) · [SVG](figures/F04-02.svg)

## F04-03　多轴阶跃   ·   工况 7

![多轴阶跃   ·   工况 7](figures/F04-03.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_7.npz，results/phase4/formal/mlp_7.npz`。 [PDF](figures/F04-03.pdf) · [SVG](figures/F04-03.svg)

## F04-04　正弦跟踪   ·   工况 203

![正弦跟踪   ·   工况 203](figures/F04-04.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_203.npz，results/phase4/formal/mlp_203.npz`。 [PDF](figures/F04-04.pdf) · [SVG](figures/F04-04.svg)

## F04-05　随机组合   ·   工况 194

![随机组合   ·   工况 194](figures/F04-05.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_194.npz，results/phase4/formal/mlp_194.npz`。 [PDF](figures/F04-05.pdf) · [SVG](figures/F04-05.svg)

## F04-06　三种控制器的正弦响应   ·   工况 203

![三种控制器的正弦响应   ·   工况 203](figures/F04-06.png)

独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差。来源 `results/phase4/formal/pid_203.npz，results/phase4/formal/mlp_203.npz，results/phase6_extra/runs/LSTM-10_20261214/fixed_203_0.npz`。 [PDF](figures/F04-06.pdf) · [SVG](figures/F04-06.svg)
