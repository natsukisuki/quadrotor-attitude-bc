# 实验总索引

[工作簿](tables/EXPERIMENT_RESULTS.xlsx) · [表格定义](tables/README.md) · [精选图解](figures_selected/FIGURE_GUIDE.md) · [失败对照](11_failure_cases/README.md) · [总结](PROJECT_SUMMARY.md)

EXP 为 14 个研究问题，环境核验作为前置工作。T 为工作表和同号 CSV，F 为原图号。最后一列为原项目外部出处。

|编号|实验|目的|对象|指标|结果|代表图|外部来源|
|---|---|---|---|---|---|---|---|
|EXP-01|专家数据采集|检查覆盖和限幅|官方 PID|条数、帧数、限幅率|[T01 数据集统计](tables/01_数据集统计.csv)|[F02-01](02_dataset/figures/F02-01.png)、[F02-02](02_dataset/figures/F02-02.png)|`datasets/phase2/formal`|
|EXP-02|基础 MLP|验证单步模仿|PID、MLP #211|验证 MSE、动作 RMSE|[T02 模型结构](tables/02_模型结构.csv)、[T03 训练超参数](tables/03_训练超参数.csv)、[T04 MLP训练结果](tables/04_MLP训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)|[F03-01](03_mlp_training/figures/F03-01.png)、[F03-03](03_mlp_training/figures/F03-03.png)|`results/phase3/{train,test}`|
|EXP-03|常规闭环|同参考独立反馈|PID、MLP|达标率、RMSE、调节时间|[T10 常规闭环性能](tables/10_常规闭环性能.csv)|[F04-01](04_closed_loop/figures/F04-01.png)、[F04-02](04_closed_loop/figures/F04-02.png)、[F04-03](04_closed_loop/figures/F04-03.png)、[F04-04](04_closed_loop/figures/F04-04.png)|`results/phase4/{formal,metrics}`|
|EXP-04|数据量消融|比较覆盖和预算|D25、D50、D100|两套预算误差|[T05 数据量消融](tables/05_数据量消融.csv)|[F05-01](05_ablation/figures/F05-01.png)|`results/phase{5,5_extra}/stats`|
|EXP-05|历史消融|区分真实历史与参数量|H1、H5 各间隔与 Repeat|动作与跟踪误差|[T06 历史输入消融](tables/06_历史输入消融.csv)|[F05-02](05_ablation/figures/F05-02.png)|`results/phase{5,5_extra}/runs`|
|EXP-06|泛化及动态边界|七类外推与时频扫描|PID、MLP、LSTM|通过、完整、共同32条RMSE|[T11 泛化实验](tables/11_泛化实验.csv)|[F06-02](06_generalization/figures/F06-02.png)|`results/phase{5_extra,6_extra}/stats/cases.csv`|
|EXP-07|强扰动恢复|比较终止标准和观察时间|PID、主 MLP、LSTM|恢复数与完整数|[T12 强扰动恢复](tables/12_强扰动恢复.csv)|[F09-01](09_robustness/figures/F09-01.png)|`results/phase{5_extra,6,6_extra}/runs`|
|EXP-08|观测噪声|分离角与速率噪声|PID、RatePID、主网络|动作差、限幅率|[T13 噪声及控制输出](tables/13_噪声及控制输出.csv)|[F09-03](09_robustness/figures/F09-03.png)|`results/phase5_extra/noise_channels.csv 及 T13`|
|EXP-09|LSTM 窗口|比较近期信息跨度|LSTM-5、10、25|训练与离线误差|[T07 LSTM训练结果](tables/07_LSTM训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)|[F10-01](10_model_comparison/figures/F10-01.png)|`results/phase6/{train,offline}`|
|EXP-10|综合性能|对比控制收益与代价|PID、MLP、LSTM|常规精度与恢复率|[T10 常规闭环性能](tables/10_常规闭环性能.csv)、[T16 最终核心结果](tables/16_最终核心结果.csv)|[F10-02](10_model_comparison/figures/F10-02.png)、[F10-08](10_model_comparison/figures/F10-08.png)|`results/phase6_extra/stats`|
|EXP-11|首次微调|同种子配对|LSTM 原训与微调|离线和闭环降幅|[T07 LSTM训练结果](tables/07_LSTM训练结果.csv)、[T09 离线拟合对比](tables/09_离线拟合对比.csv)、[T10 常规闭环性能](tables/10_常规闭环性能.csv)|[F10-03](10_model_comparison/figures/F10-03.png)|`results/phase6_extra/{train,stats}`|
|EXP-12|收敛性复查|核验平台证据|全部60份|改善率、CV、类别|[T08 收敛性分析](tables/08_收敛性分析.csv)|[F08-01](08_convergence/figures/F08-01.png)|`results/convergence_review/statistics`|
|EXP-13|计算性能|拆分串行与在线负载|PID、主网络|均值、P95/99、超期|[T14 计算成本](tables/14_计算成本.csv)、[T18 仿真在线计时](tables/18_仿真在线计时.csv)|[F10-05](10_model_comparison/figures/F10-05.png)|`results/phase{6,6_extra}/stats/{serial,live}.csv`|
|EXP-14|典型失效|辨别未达标、越界与掉高|PID、MLP、LSTM|终止时间与原因|[T15 典型失败案例](tables/15_典型失败案例.csv)|[F11-5022](11_failure_cases/figures/F11-5022.png)|`T15 各工况 NPZ`|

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

[环境与哈希](01_environment/README.md) · [统计脚本](scripts/tables.py) · [绘图脚本](scripts/figures.py) · [复核脚本](scripts/audit.py) · [现场演示](12_defense_demo/DEMO_GUIDE.md)

## 全部图谱与来源

|图号 / 浏览|矢量版|原始来源或表号|
|---|---|---|
|[F02-01 五类指令的轨迹数与样本量](02_dataset/figures/F02-01.png)|[PDF](02_dataset/figures/F02-01.pdf) · [SVG](02_dataset/figures/F02-01.svg)|`T01`|
|[F02-02 PID 专家在五类指令下的姿态响应](02_dataset/figures/F02-02.png)|[PDF](02_dataset/figures/F02-02.pdf) · [SVG](02_dataset/figures/F02-02.svg)|`datasets/phase2/formal/ep_{0015,0046,0007,0203,0194}.npz`|
|[F02-03 按完整轨迹分层划分](02_dataset/figures/F02-03.png)|[PDF](02_dataset/figures/F02-03.pdf) · [SVG](02_dataset/figures/F02-03.svg)|`T01，A01`|
|[F02-04 姿态角的全量分布](02_dataset/figures/F02-04.png)|[PDF](02_dataset/figures/F02-04.pdf) · [SVG](02_dataset/figures/F02-04.svg)|`A01 全部正式NPZ`|
|[F02-05 世界角速度的全量分布](02_dataset/figures/F02-05.png)|[PDF](02_dataset/figures/F02-05.pdf) · [SVG](02_dataset/figures/F02-05.svg)|`A01 全部正式NPZ`|
|[F02-06 专家控制增量的全量分布](02_dataset/figures/F02-06.png)|[PDF](02_dataset/figures/F02-06.pdf) · [SVG](02_dataset/figures/F02-06.svg)|`A01 全部正式NPZ`|
|[F02-07 轴限幅与电机饱和检查](02_dataset/figures/F02-07.png)|[PDF](02_dataset/figures/F02-07.pdf) · [SVG](02_dataset/figures/F02-07.svg)|`T01`|
|[F03-01 基础 MLP 的训练损失与学习率](03_mlp_training/figures/F03-01.png)|[PDF](03_mlp_training/figures/F03-01.pdf) · [SVG](03_mlp_training/figures/F03-01.svg)|`results/phase3/train/history.csv`|
|[F03-02 基础 MLP 最后 50 个验证周期](03_mlp_training/figures/F03-02.png)|[PDF](03_mlp_training/figures/F03-02.pdf) · [SVG](03_mlp_training/figures/F03-02.svg)|`results/phase3/train/history.csv`|
|[F03-03 随机组合 #194 的专家动作与离线预测](03_mlp_training/figures/F03-03.png)|[PDF](03_mlp_training/figures/F03-03.pdf) · [SVG](03_mlp_training/figures/F03-03.svg)|`results/phase3/test/predictions.npz`|
|[F03-04 随机组合 #194 的三轴预测误差](03_mlp_training/figures/F03-04.png)|[PDF](03_mlp_training/figures/F03-04.pdf) · [SVG](03_mlp_training/figures/F03-04.svg)|`results/phase3/test/predictions.npz`|
|[F03-05 测试集的预测与专家标签](03_mlp_training/figures/F03-05.png)|[PDF](03_mlp_training/figures/F03-05.pdf) · [SVG](03_mlp_training/figures/F03-05.svg)|`results/phase3/test/predictions.npz`|
|[F03-06 测试集三轴误差分布](03_mlp_training/figures/F03-06.png)|[PDF](03_mlp_training/figures/F03-06.pdf) · [SVG](03_mlp_training/figures/F03-06.svg)|`results/phase3/test/predictions.npz`|
|[F04-01 初始镇定   ·   工况 15](04_closed_loop/figures/F04-01.png)|[PDF](04_closed_loop/figures/F04-01.pdf) · [SVG](04_closed_loop/figures/F04-01.svg)|`results/phase4/formal/pid_15.npz，results/phase4/formal/mlp_15.npz`|
|[F04-02 单轴阶跃   ·   工况 46](04_closed_loop/figures/F04-02.png)|[PDF](04_closed_loop/figures/F04-02.pdf) · [SVG](04_closed_loop/figures/F04-02.svg)|`results/phase4/formal/pid_46.npz，results/phase4/formal/mlp_46.npz`|
|[F04-03 多轴阶跃   ·   工况 7](04_closed_loop/figures/F04-03.png)|[PDF](04_closed_loop/figures/F04-03.pdf) · [SVG](04_closed_loop/figures/F04-03.svg)|`results/phase4/formal/pid_7.npz，results/phase4/formal/mlp_7.npz`|
|[F04-04 正弦跟踪   ·   工况 203](04_closed_loop/figures/F04-04.png)|[PDF](04_closed_loop/figures/F04-04.pdf) · [SVG](04_closed_loop/figures/F04-04.svg)|`results/phase4/formal/pid_203.npz，results/phase4/formal/mlp_203.npz`|
|[F04-05 随机组合   ·   工况 194](04_closed_loop/figures/F04-05.png)|[PDF](04_closed_loop/figures/F04-05.pdf) · [SVG](04_closed_loop/figures/F04-05.svg)|`results/phase4/formal/pid_194.npz，results/phase4/formal/mlp_194.npz`|
|[F04-06 三种控制器的正弦响应   ·   工况 203](04_closed_loop/figures/F04-06.png)|[PDF](04_closed_loop/figures/F04-06.pdf) · [SVG](04_closed_loop/figures/F04-06.svg)|`results/phase4/formal/pid_203.npz，results/phase4/formal/mlp_203.npz，results/phase6_extra/runs/LSTM-10_20261214/fixed_203_0.npz`|
|[F05-01 训练轨迹数量对离线与闭环误差的影响](05_ablation/figures/F05-01.png)|[PDF](05_ablation/figures/F05-01.pdf) · [SVG](05_ablation/figures/F05-01.svg)|`T05`|
|[F05-02 历史间隔与重复当前帧对照](05_ablation/figures/F05-02.png)|[PDF](05_ablation/figures/F05-02.pdf) · [SVG](05_ablation/figures/F05-02.svg)|`T06`|
|[F05-03 各配置在不同训练种子下的离线误差](05_ablation/figures/F05-03.png)|[PDF](05_ablation/figures/F05-03.pdf) · [SVG](05_ablation/figures/F05-03.svg)|`T09`|
|[F06-01 七类泛化工况达标率（%）](06_generalization/figures/F06-01.png)|[PDF](06_generalization/figures/F06-01.pdf) · [SVG](06_generalization/figures/F06-01.svg)|`T11`|
|[F06-02 固定泛化集的达标率与完整率](06_generalization/figures/F06-02.png)|[PDF](06_generalization/figures/F06-02.pdf) · [SVG](06_generalization/figures/F06-02.svg)|`T11`|
|[F06-03 大阶跃持续时间与达标率](06_generalization/figures/F06-03.png)|[PDF](06_generalization/figures/F06-03.pdf) · [SVG](06_generalization/figures/F06-03.svg)|`A02，套件 step`|
|[F06-04 正弦频率与跟踪误差](06_generalization/figures/F06-04.png)|[PDF](06_generalization/figures/F06-04.pdf) · [SVG](06_generalization/figures/F06-04.svg)|`A02，套件 sine`|
|[F07-01 LSTM-5 的原始训练与首次微调](07_lstm/figures/F07-01.png)|[PDF](07_lstm/figures/F07-01.pdf) · [SVG](07_lstm/figures/F07-01.svg)|`T07 各行历史文件`|
|[F07-02 LSTM-10 的原始训练与首次微调](07_lstm/figures/F07-02.png)|[PDF](07_lstm/figures/F07-02.pdf) · [SVG](07_lstm/figures/F07-02.svg)|`T07 各行历史文件`|
|[F07-03 LSTM-25 的原始训练与首次微调](07_lstm/figures/F07-03.png)|[PDF](07_lstm/figures/F07-03.pdf) · [SVG](07_lstm/figures/F07-03.svg)|`T07 各行历史文件`|
|[F07-04 LSTM 窗口长度与微调前后表现](07_lstm/figures/F07-04.png)|[PDF](07_lstm/figures/F07-04.pdf) · [SVG](07_lstm/figures/F07-04.svg)|`T09、T10`|
|[F07-05 相同五帧历史与 600 周期预算下的结构对照](07_lstm/figures/F07-05.png)|[PDF](07_lstm/figures/F07-05.pdf) · [SVG](07_lstm/figures/F07-05.svg)|`T09、T10`|
|[F08-01 LSTM-10 通过原严格判据的训练实例](08_convergence/figures/F08-01.png)|[PDF](08_convergence/figures/F08-01.pdf) · [SVG](08_convergence/figures/F08-01.svg)|`T07、T08，LSTM-10 / 20261214`|
|[F08-02 三种历史窗口的验证误差](08_convergence/figures/F08-02.png)|[PDF](08_convergence/figures/F08-02.pdf) · [SVG](08_convergence/figures/F08-02.svg)|`T07 各历史文件`|
|[F08-03 平台判据敏感性   ·   满足改善率条件的模型数](08_convergence/figures/F08-03.png)|[PDF](08_convergence/figures/F08-03.pdf) · [SVG](08_convergence/figures/F08-03.svg)|`results/convergence_review/statistics/sensitivity.csv`|
|[F08-04 60 份正式记录的工程分类   ·   数量（份）](08_convergence/figures/F08-04.png)|[PDF](08_convergence/figures/F08-04.pdf) · [SVG](08_convergence/figures/F08-04.svg)|`T08`|
|[F09-01 终止条件与观察时长对强脉冲恢复率的影响](09_robustness/figures/F09-01.png)|[PDF](09_robustness/figures/F09-01.pdf) · [SVG](09_robustness/figures/F09-01.svg)|`T12`|
|[F09-02 分强度的双方向恢复结果](09_robustness/figures/F09-02.png)|[PDF](09_robustness/figures/F09-02.pdf) · [SVG](09_robustness/figures/F09-02.svg)|`T12，A02 relaxed 5s`|
|[F09-03 观测噪声对动作变化和轴限幅的影响](09_robustness/figures/F09-03.png)|[PDF](09_robustness/figures/F09-03.pdf) · [SVG](09_robustness/figures/F09-03.svg)|`T13，N0 与 N3`|
|[F09-04 外力矩撤除后的姿态恢复过程](09_robustness/figures/F09-04.png)|[PDF](09_robustness/figures/F09-04.pdf) · [SVG](09_robustness/figures/F09-04.svg)|`A02 relaxed_5011_1.9，5s`|
|[F09-05 姿态回正后仍可能持续掉高](09_robustness/figures/F09-05.png)|[PDF](09_robustness/figures/F09-05.pdf) · [SVG](09_robustness/figures/F09-05.svg)|`T15，relaxed_5011_1.9`|
|[F10-01 学习控制器的离线拟合误差](10_model_comparison/figures/F10-01.png)|[PDF](10_model_comparison/figures/F10-01.pdf) · [SVG](10_model_comparison/figures/F10-01.svg)|`T09`|
|[F10-02 PID 与学习控制器的常规跟踪误差](10_model_comparison/figures/F10-02.png)|[PDF](10_model_comparison/figures/F10-02.pdf) · [SVG](10_model_comparison/figures/F10-02.svg)|`T10`|
|[F10-03 同一种子微调前后，离线与闭环的误差各降低多少](10_model_comparison/figures/F10-03.png)|[PDF](10_model_comparison/figures/F10-03.pdf) · [SVG](10_model_comparison/figures/F10-03.svg)|`T09、T10`|
|[F10-04 反例   ·   更低的离线误差伴随更少的成功工况](10_model_comparison/figures/F10-04.png)|[PDF](10_model_comparison/figures/F10-04.pdf) · [SVG](10_model_comparison/figures/F10-04.svg)|`T16，LSTM-25 / 20261216`|
|[F10-05 串行回放的网络推理与控制计算耗时](10_model_comparison/figures/F10-05.png)|[PDF](10_model_comparison/figures/F10-05.pdf) · [SVG](10_model_comparison/figures/F10-05.svg)|`T14`|
|[F10-06 窗口长度和网络参数量](10_model_comparison/figures/F10-06.png)|[PDF](10_model_comparison/figures/F10-06.pdf) · [SVG](10_model_comparison/figures/F10-06.svg)|`T02`|
|[F10-07 串行控制耗时与 240 Hz 周期预算](10_model_comparison/figures/F10-07.png)|[PDF](10_model_comparison/figures/F10-07.pdf) · [SVG](10_model_comparison/figures/F10-07.svg)|`T14，T18`|
|[F10-08 离线精度、强扰动恢复与控制计算成本](10_model_comparison/figures/F10-08.png)|[PDF](10_model_comparison/figures/F10-08.pdf) · [SVG](10_model_comparison/figures/F10-08.svg)|`T09、T12、T14`|
|[F11-168 正弦跟踪超出误差门槛   ·   168](11_failure_cases/figures/F11-168.png)|[PDF](11_failure_cases/figures/F11-168.pdf) · [SVG](11_failure_cases/figures/F11-168.svg)|`results/phase5_extra/runs/PID/fixed_168_0.npz，results/phase5_extra/runs/old_D100_20261214/fixed_168_0.npz`|
|[F11-194 首次动作反号后仍达标   ·   194](11_failure_cases/figures/F11-194.png)|[PDF](11_failure_cases/figures/F11-194.pdf) · [SVG](11_failure_cases/figures/F11-194.svg)|`results/phase5_extra/runs/PID/fixed_194_0.npz，results/phase5_extra/runs/old_D100_20261214/fixed_194_0.npz`|
|[F11-5007 大阶跃下提前越界   ·   5007](11_failure_cases/figures/F11-5007.png)|[PDF](11_failure_cases/figures/F11-5007.pdf) · [SVG](11_failure_cases/figures/F11-5007.svg)|`results/phase5_extra/runs/PID/fixed_5007_0.npz，results/phase6/runs/LSTM-25_20261216/fixed_5007_0.npz，results/phase6_extra/runs/LSTM-25_20261216/fixed_5007_0.npz`|
|[F11-5011 强脉冲后回正与掉高   ·   5011](11_failure_cases/figures/F11-5011.png)|[PDF](11_failure_cases/figures/F11-5011.pdf) · [SVG](11_failure_cases/figures/F11-5011.svg)|`results/phase5_extra/runs/PID/relaxed_5011_1.9.npz，results/phase6/runs/LSTM-25_20261215/relaxed_5011_1.9.npz，results/phase6_extra/runs/LSTM-25_20261215/relaxed_5011_1.9.npz`|
|[F11-5019 强联合噪声下的动作波动   ·   5019](11_failure_cases/figures/F11-5019.png)|[PDF](11_failure_cases/figures/F11-5019.pdf) · [SVG](11_failure_cases/figures/F11-5019.svg)|`results/phase5_extra/runs/PID/noise_5019_N3.npz，results/phase5_extra/runs/old_D100_20261214/noise_5019_N3.npz，results/phase6_extra/runs/LSTM-10_20261214/noise_5019_N3.npz`|
|[F11-5022 微调后新增 Pitch 越界   ·   5022](11_failure_cases/figures/F11-5022.png)|[PDF](11_failure_cases/figures/F11-5022.pdf) · [SVG](11_failure_cases/figures/F11-5022.svg)|`results/phase5_extra/runs/PID/fixed_5022_0.npz，results/phase6/runs/LSTM-25_20261216/fixed_5022_0.npz，results/phase6_extra/runs/LSTM-25_20261216/fixed_5022_0.npz`|
|[F11-5023 大初偏下新增 Pitch 越界   ·   5023](11_failure_cases/figures/F11-5023.png)|[PDF](11_failure_cases/figures/F11-5023.pdf) · [SVG](11_failure_cases/figures/F11-5023.svg)|`results/phase5_extra/runs/PID/fixed_5023_0.npz，results/phase6/runs/LSTM-25_20261216/fixed_5023_0.npz，results/phase6_extra/runs/LSTM-25_20261216/fixed_5023_0.npz`|
|[F11-5026 反向大阶跃下提前越界   ·   5026](11_failure_cases/figures/F11-5026.png)|[PDF](11_failure_cases/figures/F11-5026.pdf) · [SVG](11_failure_cases/figures/F11-5026.svg)|`results/phase5_extra/runs/PID/fixed_5026_0.npz，results/phase6/runs/LSTM-25_20261216/fixed_5026_0.npz，results/phase6_extra/runs/LSTM-25_20261216/fixed_5026_0.npz`|

## 分类浏览

- [01_environment](01_environment/README.md)
- [02_dataset](02_dataset/README.md)
- [03_mlp_training](03_mlp_training/README.md)
- [04_closed_loop](04_closed_loop/README.md)
- [05_ablation](05_ablation/README.md)
- [06_generalization](06_generalization/README.md)
- [07_lstm](07_lstm/README.md)
- [08_convergence](08_convergence/README.md)
- [09_robustness](09_robustness/README.md)
- [10_model_comparison](10_model_comparison/README.md)
- [11_failure_cases](11_failure_cases/README.md)
- [12_defense_demo](12_defense_demo/README.md)
