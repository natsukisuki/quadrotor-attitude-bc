# 实验总索引

[工作簿](EXPERIMENT_RESULTS.xlsx) · [表格定义](tables/README.md) · [精选图解](figures_selected/FIGURE_GUIDE.md) · [失败对照](failure_cases/README.md) · [总结](PROJECT_SUMMARY.md)

EXP 为 14 个研究问题，环境核验作为前置工作。T 为工作表和同号 CSV，F 为原图号。最后一列为原项目外部出处。

|编号|实验|目的|对象|指标|结果|代表图|外部来源|
|---|---|---|---|---|---|---|---|
|EXP-01|专家数据采集|检查覆盖和限幅|官方 PID|条数、帧数、限幅率|[T01 数据集统计](tables/01_数据集统计.csv)|[F02-01](figures_selected/01_数据集构成.png)、[F02-02](figures_selected/02_典型PID专家轨迹.png)|`datasets/phase2/formal`|
|EXP-02|基础 MLP|验证单步模仿|PID、MLP #211|验证 MSE、动作 RMSE|[T02 模型结构](tables/02_模型结构.csv)、[T03 训练超参数](tables/03_训练超参数.csv)、[T04 MLP训练结果](tables/04_MLP训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)|[F03-01](figures_selected/03_基础MLP训练收敛.png)、[F03-03](figures_selected/04_MLP控制量预测.png)|`results/phase3/{train,test}`|
|EXP-03|常规闭环|同参考独立反馈|PID、MLP|达标率、RMSE、调节时间|[T10 常规闭环性能](tables/10_常规闭环性能.csv)|[F04-01](figures_selected/05_姿态镇定.png)、[F04-02](figures_selected/06_单轴阶跃.png)、[F04-03](figures_selected/07_多轴阶跃.png)、[F04-04](figures_selected/08_正弦跟踪.png)|`results/phase4/{formal,metrics}`|
|EXP-04|数据量消融|比较覆盖和预算|D25、D50、D100|两套预算误差|[T05 数据量消融](tables/05_数据量消融.csv)|[F05-01](figures_selected/09_数据量消融.png)|`results/phase{5,5_extra}/stats`|
|EXP-05|历史消融|区分真实历史与参数量|H1、H5 各间隔与 Repeat|动作与跟踪误差|[T06 历史输入消融](tables/06_历史输入消融.csv)|[F05-02](figures_selected/10_历史输入消融.png)|`results/phase{5,5_extra}/runs`|
|EXP-06|泛化及动态边界|七类外推与时频扫描|PID、MLP、LSTM|通过、完整、共同32条RMSE|[T11 泛化实验](tables/11_泛化实验.csv)|[F06-02](figures_selected/14_泛化通过率.png)|`results/phase{5_extra,6_extra}/stats/cases.csv`|
|EXP-07|强扰动恢复|比较终止标准和观察时间|PID、主 MLP、LSTM|恢复数与完整数|[T12 强扰动恢复](tables/12_强扰动恢复.csv)|[F09-01](figures_selected/15_强扰动恢复.png)|`results/phase{5_extra,6,6_extra}/runs`|
|EXP-08|观测噪声|分离角与速率噪声|PID、RatePID、主网络|动作差、限幅率|[T13 噪声及控制输出](tables/13_噪声及控制输出.csv)|[F09-03](figures_selected/16_观测噪声影响.png)|`results/phase5_extra/noise_channels.csv 及 T13`|
|EXP-09|LSTM 窗口|比较近期信息跨度|LSTM-5、10、25|训练与离线误差|[T07 LSTM训练结果](tables/07_LSTM训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)|[F10-01](figures_selected/12_离线精度.png)|`results/phase6/{train,offline}`|
|EXP-10|综合性能|对比控制收益与代价|PID、MLP、LSTM|常规精度与恢复率|[T10 常规闭环性能](tables/10_常规闭环性能.csv)、[T16 最终核心结果](tables/16_最终核心结果.csv)|[F10-02](figures_selected/13_常规闭环精度.png)、[F10-08](figures_selected/20_性能综合比较.png)|`results/phase6_extra/stats`|
|EXP-11|首次微调|同种子配对|LSTM 原训与微调|离线和闭环降幅|[T07 LSTM训练结果](tables/07_LSTM训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)、[T10 常规闭环性能](tables/10_常规闭环性能.csv)|[F10-03](figures_selected/17_离线与闭环收益.png)|`results/phase6_extra/{train,stats}`|
|EXP-12|收敛性复查|核验平台证据|全部60份|改善率、CV、类别|[T08 收敛性分析](tables/08_收敛性分析.csv)|[F08-01](figures_selected/11_LSTM收敛复查.png)|`results/convergence_review/statistics`|
|EXP-13|计算性能|拆分串行与在线负载|PID、主网络|均值、P95/99、超期|[T14 计算成本](tables/14_计算成本.csv)、[T18 仿真在线计时](tables/18_仿真在线计时.csv)|[F10-05](figures_selected/19_计算成本.png)|`results/phase{6,6_extra}/stats/{serial,live}.csv`|
|EXP-14|典型失效|辨别未达标、越界与掉高|PID、MLP、LSTM|终止时间与原因|[T15 典型失败案例](tables/15_典型失败案例.csv)|[F11-5022](figures_selected/18_典型越界.png)|`T15 各工况 NPZ`|

## 数据表与统计方法

每张表均可独立取数。T17 说明原始出处，T16 额外列出答辩用的单种子对照。

- [T01 数据集统计](tables/01_数据集统计.csv)
- [T02 模型结构](tables/02_模型结构.csv)
- [T03 训练超参数](tables/03_训练超参数.csv)
- [T04 MLP训练结果](tables/04_MLP训练结果.csv)
- [T05 数据量消融](tables/05_数据量消融.csv)
- [T06 历史输入消融](tables/06_历史输入消融.csv)
- [T07 LSTM训练结果](tables/07_LSTM训练结果.csv)
- [T08 收敛性分析](tables/08_收敛性分析.csv)
- [T09 离线拟合对比](tables/09_离线拟合对比.csv)
- [T10 常规闭环性能](tables/10_常规闭环性能.csv)
- [T11 泛化实验](tables/11_泛化实验.csv)
- [T12 强扰动恢复](tables/12_强扰动恢复.csv)
- [T13 噪声及控制输出](tables/13_噪声及控制输出.csv)
- [T14 计算成本](tables/14_计算成本.csv)
- [T15 典型失败案例](tables/15_典型失败案例.csv)
- [T16 最终核心结果](tables/16_最终核心结果.csv)
- [T17 数据来源](tables/17_数据来源.csv)
- [T18 仿真在线计时](tables/18_仿真在线计时.csv)

完整项目另有 56 张图。本包保留 20 张精选图、其余典型失效和高度诊断。未随包提供的图号与源码、NPZ 路径均为外部引用。
