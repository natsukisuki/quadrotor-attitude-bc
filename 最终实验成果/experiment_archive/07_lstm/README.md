# 07　LSTM

EXP-09、11。窗口内共享权重，跨窗口不传隐藏状态，首帧填充。原训与首次微调为不同阶段的历史曲线，微调起点为原最佳点。T07 的继承原周期列给出配对关系。

[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)


## F07-01　LSTM-5 的原始训练与首次微调

![LSTM-5 的原始训练与首次微调](figures/F07-01.png)

各列周期独立，微调从原最佳点开始。原始曲线保留全部波动。来源 `T07 各行历史文件`。 [PDF](figures/F07-01.pdf) · [SVG](figures/F07-01.svg)

## F07-02　LSTM-10 的原始训练与首次微调

![LSTM-10 的原始训练与首次微调](figures/F07-02.png)

各列周期独立，微调从原最佳点开始。原始曲线保留全部波动。来源 `T07 各行历史文件`。 [PDF](figures/F07-02.pdf) · [SVG](figures/F07-02.svg)

## F07-03　LSTM-25 的原始训练与首次微调

![LSTM-25 的原始训练与首次微调](figures/F07-03.png)

各列周期独立，微调从原最佳点开始。原始曲线保留全部波动。来源 `T07 各行历史文件`。 [PDF](figures/F07-03.pdf) · [SVG](figures/F07-03.svg)

## F07-04　LSTM 窗口长度与微调前后表现

![LSTM 窗口长度与微调前后表现](figures/F07-04.png)

三种子均值 ± 样本标准差。下图为常规闭环局部刻度点图。来源 `T09、T10`。 [PDF](figures/F07-04.pdf) · [SVG](figures/F07-04.svg)

## F07-05　相同五帧历史与 600 周期预算下的结构对照

![相同五帧历史与 600 周期预算下的结构对照](figures/F07-05.png)

三种子均值 ± 样本标准差，右图为常规闭环局部刻度点图。来源 `T09、T10`。 [PDF](figures/F07-05.pdf) · [SVG](figures/F07-05.svg)
