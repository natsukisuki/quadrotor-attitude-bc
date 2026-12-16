# 03　基础 MLP

EXP-02。T04 的 D100-240 种子 20261214 为第 211 周期演示模型。测试预测和标签位于 results/phase3/test/predictions.npz。Loss 取未限幅标准化输出，误差图取反标准化限幅后预测。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)


## F03-01　基础 MLP 的训练损失与学习率

![基础 MLP 的训练损失与学习率](figures/F03-01.png)

种子 20261214，最佳验证 MSE 0.056031，末值 0.056062，上图为对数轴。来源 `results/phase3/train/history.csv`。 [PDF](figures/F03-01.pdf) · [SVG](figures/F03-01.svg)

## F03-02　基础 MLP 最后 50 个验证周期

![基础 MLP 最后 50 个验证周期](figures/F03-02.png)

种子 20261214，最佳验证 MSE 0.056031，末值 0.056062，两图纵轴独立。来源 `results/phase3/train/history.csv`。 [PDF](figures/F03-02.pdf) · [SVG](figures/F03-02.svg)

## F03-03　随机组合 #194 的专家动作与离线预测

![随机组合 #194 的专家动作与离线预测](figures/F03-03.png)

基础 MLP 第 211 周期，输入来自同一条专家轨迹，首帧 Pitch 误差约 2997 ΔPWM。来源 `results/phase3/test/predictions.npz`。 [PDF](figures/F03-03.pdf) · [SVG](figures/F03-03.svg)

## F03-04　随机组合 #194 的三轴预测误差

![随机组合 #194 的三轴预测误差](figures/F03-04.png)

基础 MLP 第 211 周期，输入来自同一条专家轨迹，首帧 Pitch 误差约 2997 ΔPWM。来源 `results/phase3/test/predictions.npz`。 [PDF](figures/F03-04.pdf) · [SVG](figures/F03-04.svg)

## F03-05　测试集的预测与专家标签

![测试集的预测与专家标签](figures/F03-05.png)

基础 MLP，全部 21960 个测试帧，虚线为完全一致。来源 `results/phase3/test/predictions.npz`。 [PDF](figures/F03-05.pdf) · [SVG](figures/F03-05.svg)

## F03-06　测试集三轴误差分布

![测试集三轴误差分布](figures/F03-06.png)

基础 MLP，全部 21960 个测试帧，预测减专家。来源 `results/phase3/test/predictions.npz`。 [PDF](figures/F03-06.pdf) · [SVG](figures/F03-06.svg)
