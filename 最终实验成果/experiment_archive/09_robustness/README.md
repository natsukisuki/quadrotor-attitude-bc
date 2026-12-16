# 09　鲁棒性

EXP-07、08。A02 中 relaxed 2 s 与 5 s 共享同一文件，不能重复计次。噪声 N1 角、N2 速率、N3 联合。动作相邻差 RMS 保留阶跃瞬态，轴限幅与 PWM 饱和分别解释。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)


## F09-01　终止条件与观察时长对强脉冲恢复率的影响

![终止条件与观察时长对强脉冲恢复率的影响](figures/F09-01.png)

PID 每协议 16 次，网络每组 48 次，误差棒为种子间样本标准差。放宽 2 s 是 5 s 截面。来源 `T12`。 [PDF](figures/F09-01.pdf) · [SVG](figures/F09-01.svg)

## F09-02　分强度的双方向恢复结果

![分强度的双方向恢复结果](figures/F09-02.png)

每种子每档 2 个方向，误差棒为种子样本标准差，可超出比例边界。来源 `T12，A02 relaxed 5s`。 [PDF](figures/F09-02.pdf) · [SVG](figures/F09-02.svg)

## F09-03　观测噪声对动作变化和轴限幅的影响

![观测噪声对动作变化和轴限幅的影响](figures/F09-03.png)

每级双方向。神经网络为三种子均值，误差棒为样本标准差。PID 为确定性对照。来源 `T13，N0 与 N3`。 [PDF](figures/F09-03.pdf) · [SVG](figures/F09-03.svg)

## F09-04　外力矩撤除后的姿态恢复过程

![外力矩撤除后的姿态恢复过程](figures/F09-04.png)

灰带为 +X 方向 1.9 mN·m 脉冲，网络种子 20261214，放宽条件。来源 `A02 relaxed_5011_1.9，5s`。 [PDF](figures/F09-04.pdf) · [SVG](figures/F09-04.svg)

## F09-05　姿态回正后仍可能持续掉高

![姿态回正后仍可能持续掉高](figures/F09-05.png)

+X 脉冲 1.9 mN·m，放宽 5 s，种子 20261215，虚线为高度下限，叉号为终止点。来源 `T15，relaxed_5011_1.9`。 [PDF](figures/F09-05.pdf) · [SVG](figures/F09-05.svg)
