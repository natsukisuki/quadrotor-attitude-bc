# 08　收敛复查

EXP-12。基础完整曲线与局部尾窗见 F03-01、F03-02。敏感性图只改变复查阈值，不改变原结论。微调工程分类为 1A、2B、6C。原训与 MLP 的原严格判据不适用。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)

[基础全程](../03_mlp_training/figures/F03-01.png) · [基础末段](../03_mlp_training/figures/F03-02.png)

## F08-01　LSTM-10 通过原严格判据的训练实例

![LSTM-10 通过原严格判据的训练实例](figures/F08-01.png)

种子 20261214。左上对数轴，圆点为验证最低值。微调在最低学习率运行 187 周期。来源 `T07、T08，LSTM-10 / 20261214`。 [PDF](figures/F08-01.pdf) · [SVG](figures/F08-01.svg)

## F08-02　三种历史窗口的验证误差

![三种历史窗口的验证误差](figures/F08-02.png)

逐周期三种子均值，仅取各组共同记录区间，左图为对数轴。个体曲线见 F07-01 至 03。来源 `T07 各历史文件`。 [PDF](figures/F08-02.pdf) · [SVG](figures/F08-02.svg)

## F08-03　平台判据敏感性   ·   满足改善率条件的模型数

![平台判据敏感性   ·   满足改善率条件的模型数](figures/F08-03.png)

每格分母为 9，仅作敏感性分析，未叠加最低学习率条件。来源 `results/convergence_review/statistics/sensitivity.csv`。 [PDF](figures/F08-03.pdf) · [SVG](figures/F08-03.svg)

## F08-04　60 份正式记录的工程分类   ·   数量（份）

![60 份正式记录的工程分类   ·   数量（份）](figures/F08-04.png)

工程分类与原严格判据分开使用。仅微调 LSTM-10 种子 20261214 通过原严格判据。来源 `T08`。 [PDF](figures/F08-04.pdf) · [SVG](figures/F08-04.svg)
