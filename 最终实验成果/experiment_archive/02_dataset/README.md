# 02　数据集

EXP-01。先查 T01，再用 A01 连接轨迹 ID 和原项目 ep_XXXX.npz。限幅按任一轴逐帧计数，正式集与试采隔离。全量直方图仅用于描述，不参与归一化。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)


## F02-01　五类指令的轨迹数与样本量

![五类指令的轨迹数与样本量](figures/F02-01.png)

每类 60 条，指令时长决定了各类的样本权重。来源 `T01`。 [PDF](figures/F02-01.pdf) · [SVG](figures/F02-01.svg)

## F02-02　PID 专家在五类指令下的姿态响应

![PID 专家在五类指令下的姿态响应](figures/F02-02.png)

各行保留原始时长和独立纵轴，均为施加动作前的姿态。来源 `datasets/phase2/formal/ep_{0015,0046,0007,0203,0194}.npz`。 [PDF](figures/F02-02.pdf) · [SVG](figures/F02-02.svg)

## F02-03　按完整轨迹分层划分

![按完整轨迹分层划分](figures/F02-03.png)

各动作按 48 / 6 / 6 划分，帧数分别为 175680、21960、21960。来源 `T01，A01`。 [PDF](figures/F02-03.pdf) · [SVG](figures/F02-03.svg)

## F02-04　姿态角的全量分布

![姿态角的全量分布](figures/F02-04.png)

219600 帧，单轴 65 个等宽区间。来源 `A01 全部正式NPZ`。 [PDF](figures/F02-04.pdf) · [SVG](figures/F02-04.svg)

## F02-05　世界角速度的全量分布

![世界角速度的全量分布](figures/F02-05.png)

219600 帧，单轴 65 个等宽区间。来源 `A01 全部正式NPZ`。 [PDF](figures/F02-05.pdf) · [SVG](figures/F02-05.svg)

## F02-06　专家控制增量的全量分布

![专家控制增量的全量分布](figures/F02-06.png)

219600 帧，单轴 65 个等宽区间。来源 `A01 全部正式NPZ`。 [PDF](figures/F02-06.pdf) · [SVG](figures/F02-06.svg)

## F02-07　轴限幅与电机饱和检查

![轴限幅与电机饱和检查](figures/F02-07.png)

任一轴限幅 9614 帧，电机 PWM 饱和和环境 RPM 裁剪均为 0 帧。来源 `T01`。 [PDF](figures/F02-07.pdf) · [SVG](figures/F02-07.svg)
