# 最终实验成果｜组员与 AI 使用指南

**第一次看项目**，先读[核心结果](team_delivery/KEY_RESULTS.md)，再按任务选文件。**准备 5 分钟答辩**，直接看 [5 分钟 PPT 内容指南](PPT内容与六图讲解.md) 或 [PDF 阅读版](PPT内容与六图讲解.pdf)。查一个数字，先打开 [T16 最终核心结果](team_delivery/tables/16_最终核心结果.csv)。

这里汇总四旋翼姿态内环行为克隆项目第一至六阶段、补充训练与收敛复查。所有路径均以 `最终实验成果/` 为起点。阅读文档、取图和查表无需安装 Python。下方按用途列出文件，同一内容的多种格式或副本放在同一行，长清单可展开查看。

## 先按任务选文件

| 要完成的任务 | 先给 AI 的材料 | 需要细节时再给 |
|---|---|---|
| 了解项目、写背景和方法 | [项目总结](PROJECT_SUMMARY.md) | [数据集统计](team_delivery/tables/01_数据集统计.csv)、[模型结构](team_delivery/tables/02_模型结构.csv)、[训练超参数](team_delivery/tables/03_训练超参数.csv) |
| 做 PPT、写逐页讲解 | [5 页内容指南](PPT内容与六图讲解.md) 和对应页的 PNG | 下方“答辩六图”中的同号 CSV。只解释某张图时，给那一张即可 |
| 写实验结果、复核数字 | [核心结果](team_delivery/KEY_RESULTS.md)、[T16](team_delivery/tables/16_最终核心结果.csv) | [统计口径](experiment_archive/tables/README.md)、[T17 数据来源](experiment_archive/tables/17_数据来源.csv)与具体分项表 |
| 挑选报告插图、写图注 | [20 张精选图解](team_delivery/figures_selected/FIGURE_GUIDE.md) | 需要额外对照时查[完整图谱与实验索引](experiment_archive/EXPERIMENT_INDEX.md) |
| 回答“为什么拟合好仍会越界” | [图 06](PPT推荐图片/06_微调后新增的姿态越界.png)、[案例手册](team_delivery/failure_cases/README.md) | [逐步俯仰角](PPT图表数据/图06_两条回零工况的步后俯仰角.csv)、[T15 失败记录](team_delivery/tables/15_典型失败案例.csv) |
| 现场答辩与仿真 | [45 道问答](experiment_archive/12_defense_demo/DEFENSE_QA.md)、[演示操作卡](experiment_archive/12_defense_demo/DEMO_GUIDE.md) | [演示验证记录](experiment_archive/12_defense_demo/DEMO_CHECK.csv) |

### 队友怎样把资料交给 AI

能读取仓库的 AI 可以从本页的相对路径继续查资料。只支持上传附件的 AI 通常看不到其他本地文件，请把对应的 Markdown、图片和 CSV 一起附上。若只能传一个文件来解释六张图，优先传内嵌图片的 PDF。读 Excel 不方便时，改传同号 CSV 即可。

**给 AI 的提问示例 · 写报告**

> 请先读 PROJECT_SUMMARY.md 和 team_delivery/KEY_RESULTS.md，结合 T05、T06 两张表，为课程报告的消融实验部分整理证据。分开说明数据量和历史输入各改变了什么、控制了什么。分别列出两套预算下的三种子均值与样本标准差，指出哪些结论只适用于离线拟合。请标注数据文件和所用行，缺少的材料请直接告诉我。

**给 AI 的提问示例 · 讲解图片**

> 请依据《最终实验成果》里我提供的文件，帮我完成【填写任务，如解释 PPT 图 04】。先说这张图回答的研究问题，再说明对照、坐标、单位、模型版本、种子和试验分母。用数据支持结论，每个关键数字都注明文件名、表号和筛选条件。区分实测结果和可能解释，遇到缺少的资料请指出具体文件，不要编造结果。只读资料即可，无需启动训练或仿真。

### 三个容易混淆的地方

- **图号分三套。** “PPT 图 06”是两个大初偏越界案例，“精选 06”是单轴阶跃，完整归档中的 `F04-02` 才是这张单轴阶跃图的原图号。请写清系列和编号，避免只写“图 6”。
- **同一结果可能出现多次。** `team_delivery/` 是精简阅读版，`experiment_archive/` 是完整归档。两处的工作簿、同名主表和精选图片可任选一份。引用时只统计一次。查数优先用对应明细表，查定义看 T17，查旧口径看 A04。
- **代码、权重和轨迹在哪。** 表格中的 `checkpoints/`、`datasets/`、`results/` 和 `attitude_learning/` 从仓库根目录起算。部分大体积 NPZ 仅保存在实验机。图 03、06 已导出对应逐帧数据，组员无需原始 NPZ 就能读图核数。

## 本层文档与技术路线

| 文件 | 什么时候打开 |
|---|---|
| [README.md](README.md) | 当前导航，按任务选附件、找文件和核对统计口径 |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | 六阶段技术总结。写方法、数据设计、模型结构、实验结论与局限时使用 |
| [PPT内容与六图讲解.md](PPT内容与六图讲解.md) | 可搜索和复制的逐页内容，包括评分点、用时、读图顺序、数据链接与答辩提示 |
| [PPT内容与六图讲解.pdf](PPT内容与六图讲解.pdf) | 同一份内容的 5 页阅读版，适合离线阅读、打印和上传给能看图片的 AI。需要点开原始表时用 Markdown 版 |

**PyTorch 和 PyBullet 的分工**　官方 PID 在 gym-pybullet-drones 的 CF2X 模型上生成专家示范。PyBullet 负责物理仿真，正式集含 300 条轨迹、219,600 帧。PyTorch 在 CPU 上离线训练 MLP 和 LSTM。闭环验证时，网络每帧读取当前姿态、世界系角速度和目标姿态共 9 维，预测三轴增量。反标准化和限幅后的 `u` 位于混控前，单位 ΔPWM。公共推力与混控将其转换为四路电机转速，PyBullet 更新下一步状态。物理与控制均为 240 Hz。

## 答辩六图与对应数据

**5 分钟版**　第 1 页用图 01 兼作封面，第 2–4 页用图 02、03、04，第 5 页用 [F07-05 五帧模型对照](experiment_archive/07_lstm/figures/F07-05.png)，数据见 T02 和 T16。图 05、06 留在原目录供研究查阅。目标 4 分 20 秒，预留 40 秒。

`PPT推荐图片/` 放可直接插入 PPT 的 16∶9 PNG，`矢量版/` 放同名 PDF 和 SVG。PNG 适合直接插图，PDF 适合印刷，SVG 适合支持矢量图的软件。图 01 是根据项目实现绘制的流程图，图 02–06 的取数文件在 `PPT图表数据/`。

| 推荐图与矢量版 | 讲什么 | 数据文件与用途 |
|---|---|---|
| [01_行为克隆与闭环控制框架](PPT推荐图片/01_行为克隆与闭环控制框架.png)<br>[PDF](PPT推荐图片/矢量版/01_行为克隆与闭环控制框架.pdf) · [SVG](PPT推荐图片/矢量版/01_行为克隆与闭环控制框架.svg) | 第 1 页兼封面。区分 PID 采集、PyTorch 训练和 PyBullet 反馈，说明网络替代哪一环。 | 方法示意，见[项目总结](PROJECT_SUMMARY.md)第 4–6 节及 [T01](team_delivery/tables/01_数据集统计.csv)。无对应曲线 CSV。 |
| [02_训练与验证损失](PPT推荐图片/02_训练与验证损失.png)<br>[PDF](PPT推荐图片/矢量版/02_训练与验证损失.pdf) · [SVG](PPT推荐图片/矢量版/02_训练与验证损失.svg) | 第 2 页。基础 MLP 的绿实线表示验证误差，蓝虚线表示训练误差。第 211 周期验证误差最低。 | [逐周期记录](PPT图表数据/图02_训练与验证逐周期记录.csv) 中筛选 D100-240、种子 20261214，共 240 行。另保留 601 行 LSTM-10 微调记录备查。[误差分解](PPT图表数据/图02_训练与验证误差分解.csv) 按最佳验证周期的权重复算标准化动作均方误差，57 号轨迹已计入多轴阶跃。 |
| [03_三种控制器的姿态跟踪](PPT推荐图片/03_三种控制器的姿态跟踪.png)<br>[PDF](PPT推荐图片/矢量版/03_三种控制器的姿态跟踪.pdf) · [SVG](PPT推荐图片/矢量版/03_三种控制器的姿态跟踪.svg) | 第 3 页。用工况 203 比较目标、PID、基础 MLP 和微调 LSTM-10 的三轴响应。图例仅代表这一条轨迹。 | [图03_工况203三轴姿态.csv](PPT图表数据/图03_工况203三轴姿态.csv)。960 个动作前时刻，包含目标和三种控制器的角度。 |
| [04_数据量与历史输入消融](PPT推荐图片/04_数据量与历史输入消融.png)<br>[PDF](PPT推荐图片/矢量版/04_数据量与历史输入消融.pdf) · [SVG](PPT推荐图片/矢量版/04_数据量与历史输入消融.svg) | 第 4 页。对照训练轨迹数量和五帧历史间隔。误差棒为三种子的样本标准差。 | [图04_消融均值与误差棒.csv](PPT图表数据/图04_消融均值与误差棒.csv)。16 行面板配置，列出各种子原值、均值和标准差。H1 与 D100 共用数据。 |
| [05_离线拟合与闭环表现](PPT推荐图片/05_离线拟合与闭环表现.png)<br>[PDF](PPT推荐图片/矢量版/05_离线拟合与闭环表现.pdf) · [SVG](PPT推荐图片/矢量版/05_离线拟合与闭环表现.svg) | 研究备查，主讲不使用。左图用 60 份记录比较常规跟踪，右图仅用有强扰动测试的 30 份记录。 | [图05_单种子散点.csv](PPT图表数据/图05_单种子散点.csv)。每行一个模型版本和种子。恢复率列已用 0–100 百分数，空白表示未测。 |
| [06_微调后新增的姿态越界](PPT推荐图片/06_微调后新增的姿态越界.png)<br>[PDF](PPT推荐图片/矢量版/06_微调后新增的姿态越界.pdf) · [SVG](PPT推荐图片/矢量版/06_微调后新增的姿态越界.svg) | 研究备查，主讲不使用。对照 LSTM-25 种子 20261216 微调前后在 5022、5023 的步后 Pitch，叉号是实际终止点。 | [图06_两条回零工况的步后俯仰角.csv](PPT图表数据/图06_两条回零工况的步后俯仰角.csv)。按工况、模型、已完成步数查越界时刻。提前停止之后没有补点。 |

## 两套资料各自包含什么

`team_delivery/` 适合直接写报告和挑图，`experiment_archive/` 适合查完整实验、复核数据和准备现场演示。下表中的同名文档按目录调整了相对链接。

| 组员版 · team_delivery/ | 归档版 · experiment_archive/ |
|---|---|
| [README.md](team_delivery/README.md)<br>组员阅读顺序和引用提醒。 | [README.md](experiment_archive/README.md)<br>完整归档首页，按使用目的分流。 |
| [KEY_RESULTS.md](team_delivery/KEY_RESULTS.md)<br>快速查数据规模、基准、消融和主要结论。 | [KEY_RESULTS.md](experiment_archive/KEY_RESULTS.md)<br>在完整归档内阅读同一份速查并跳转详情。 |
| [PROJECT_SUMMARY.md](team_delivery/PROJECT_SUMMARY.md)<br>单独取用组员资料时的技术总结。 | [PROJECT_SUMMARY.md](experiment_archive/PROJECT_SUMMARY.md)<br>实验技术总结，链接至完整索引及案例。 |
| [EXPERIMENT_INDEX.md](team_delivery/EXPERIMENT_INDEX.md)<br>按 EXP-01 至 EXP-14 查实验目的、表和代表图。 | [EXPERIMENT_INDEX.md](experiment_archive/EXPERIMENT_INDEX.md)<br>逐一列出全部 56 张图、图号、原始来源和矢量版本。 |
| [tables/README.md](team_delivery/tables/README.md)<br>查工作表、百分比和空白值的解释。 | [tables/README.md](experiment_archive/tables/README.md)<br>另含 A01–A04 附表和逐条工况字段说明。 |
| [figures_selected/FIGURE_GUIDE.md](team_delivery/figures_selected/FIGURE_GUIDE.md)<br>逐张查 20 张精选图的坐标、颜色、种子、结论与可用图注。 | [figures_selected/FIGURE_GUIDE.md](experiment_archive/figures_selected/FIGURE_GUIDE.md)<br>使用归档路径浏览同一套精选图解。 |
| [figures_selected/index.html](team_delivery/figures_selected/index.html)<br>克隆后用本地浏览器打开，离线浏览精选图。 | [figures_selected/index.html](experiment_archive/figures_selected/index.html)<br>归档中的同版图册，保留同目录图片才能显示。 |
| [EXPERIMENT_RESULTS.xlsx](team_delivery/EXPERIMENT_RESULTS.xlsx)<br>18 张工作表，适合筛选、复制及制表。 | [tables/EXPERIMENT_RESULTS.xlsx](experiment_archive/tables/EXPERIMENT_RESULTS.xlsx)<br>与左侧工作簿内容一致，明细 CSV 在同目录。 |

另查 [ARCHIVE_CHECK.md](experiment_archive/ARCHIVE_CHECK.md)，了解归档时完成了哪些验证、历史报告的数字为什么不同，以及哪些结论仍缺乏证据。

## 数据表与引用规则

**取数顺序**　先用 T16 定位模型，再用 T04–T15、T18 核实具体指标。T01–T18 对应 Excel 中的同号工作表。T 是本文引用表格的编号前缀，文件名从两位数字开始。CSV 使用 UTF-8 编码，可按列筛选。

- **版本与种子**　基础 MLP 是 D100-240 的 20261214 种子、第 211 个验证周期，离线 RMSE 116.35 ΔPWM。同组三种子均值是 119.78 ΔPWM。不要把单种子、三种子均值及其样本标准差合并求平均。240 和 600 是预算上限。
- **指标与单位**　训练损失是标准化 MSE，离线动作 RMSE 用 ΔPWM，闭环跟踪 RMSE 用度。主表中标为百分比的比例列在 CSV 中通常取 0–1，PPT 图 05 的百分数列已乘 100。缺失值保留为空。
- **分母与范围**　常规每种子 30 条，泛化每种子 38 条。跨版本泛化 RMSE 用共同完整的 32 条。强扰动每协议 PID 16 次，神经网络每种子 16 次、三种子合计 48 次。放宽 2 秒和 5 秒来自同一批轨迹。
- **结论边界**　首次微调后仅 1/9 的 LSTM 通过原严格平台判据。越界代表触发终止，不能据此推断终止后的运动。动作轴限幅和电机饱和分开统计。

<details>
<summary>展开查 T01–T18 的每张表及两个目录下的对应 CSV</summary>

| 组员版 CSV | 同表副本 | 用途 |
|---|---|---|
| [01_数据集统计.csv](team_delivery/tables/01_数据集统计.csv) | [归档 CSV](experiment_archive/tables/01_数据集统计.csv) | 按五类动作核对条数、帧数、时长、整轨迹划分、轴限幅和电机饱和。 |
| [02_模型结构.csv](team_delivery/tables/02_模型结构.csv) | [归档 CSV](experiment_archive/tables/02_模型结构.csv) | 查输入宽度、历史长度和间隔、有效跨度、参数量、权重字节及路径。 |
| [03_训练超参数.csv](team_delivery/tables/03_训练超参数.csv) | [归档 CSV](experiment_archive/tables/03_训练超参数.csv) | 查训练帧数、预算、遍历次数、批量、学习率、调度、早停与初始化。 |
| [04_MLP训练结果.csv](team_delivery/tables/04_MLP训练结果.csv) | [归档 CSV](experiment_archive/tables/04_MLP训练结果.csv) | 逐种子查 42 份 MLP 的实际周期、更新数、最佳验证点、测试误差、用时和历史文件。 |
| [05_数据量消融.csv](team_delivery/tables/05_数据量消融.csv) | [归档 CSV](experiment_archive/tables/05_数据量消融.csv) | 比较 D25、D50、D100 的两套预算。回答增加独立轨迹有什么作用。 |
| [06_历史输入消融.csv](team_delivery/tables/06_历史输入消融.csv) | [归档 CSV](experiment_archive/tables/06_历史输入消融.csv) | 比较 H1、H5-S1/S5/S10 与 Repeat，区分历史信息和单纯增宽输入。 |
| [07_LSTM训练结果.csv](team_delivery/tables/07_LSTM训练结果.csv) | [归档 CSV](experiment_archive/tables/07_LSTM训练结果.csv) | 逐种子配对 9 份原训和 9 份首次微调，查继承点与追加周期。 |
| [08_收敛性分析.csv](team_delivery/tables/08_收敛性分析.csv) | [归档 CSV](experiment_archive/tables/08_收敛性分析.csv) | 查 60 份记录的末窗改善、波动、严格判据与工程分类。严格判据只适用于首次微调。 |
| [09_离线拟合对比.csv](team_delivery/tables/09_离线拟合对比.csv) | [归档 CSV](experiment_archive/tables/09_离线拟合对比.csv) | 查测试动作 MSE、RMSE、MAE、P95、最大绝对误差、各轴 RMSE 和预测文件。 |
| [10_常规闭环性能.csv](team_delivery/tables/10_常规闭环性能.csv) | [归档 CSV](experiment_archive/tables/10_常规闭环性能.csv) | 查常规 30 条的角度误差、调节时间、超调、稳态、完整率与达标率。 |
| [11_泛化实验.csv](team_delivery/tables/11_泛化实验.csv) | [归档 CSV](experiment_archive/tables/11_泛化实验.csv) | 查七类泛化工况和整体结果，区分计划分母、共同完整子集和误差。 |
| [12_强扰动恢复.csv](team_delivery/tables/12_强扰动恢复.csv) | [归档 CSV](experiment_archive/tables/12_强扰动恢复.csv) | 按严格 2 秒、放宽 2 秒、放宽 5 秒核对恢复次数、低高度与恢复时间。 |
| [13_噪声及控制输出.csv](team_delivery/tables/13_噪声及控制输出.csv) | [归档 CSV](experiment_archive/tables/13_噪声及控制输出.csv) | 分离角度、角速度和联合噪声，比较动作波动、轴限幅、跟踪及 RatePID 诊断结果。 |
| [14_计算成本.csv](team_delivery/tables/14_计算成本.csv) | [归档 CSV](experiment_archive/tables/14_计算成本.csv) | 查串行回放中推理与控制计算的均值、P95、P99 和超周期次数。 |
| [15_典型失败案例.csv](team_delivery/tables/15_典型失败案例.csv) | [归档 CSV](experiment_archive/tables/15_典型失败案例.csv) | 查初始角、版本、停止时刻、原因、图号和 NPZ。表内图路径相对 experiment_archive/。 |
| [16_最终核心结果.csv](team_delivery/tables/16_最终核心结果.csv) | [归档 CSV](experiment_archive/tables/16_最终核心结果.csv) | 快速取用主要模型的最终对照数据。检查种子或口径列，恢复次数为总计。 |
| [17_数据来源.csv](team_delivery/tables/17_数据来源.csv) | [归档 CSV](experiment_archive/tables/17_数据来源.csv) | 追溯每张工作表的原始来源、统计脚本、定义和空白原因。 |
| [18_仿真在线计时.csv](team_delivery/tables/18_仿真在线计时.csv) | [归档 CSV](experiment_archive/tables/18_仿真在线计时.csv) | 查仿真在线负载下的耗时与超周期记录，和 T14 的串行回放分开报告。 |

</details>

| 仅完整归档包含的附表 | 用途 |
|---|---|
| [A01_轨迹索引.csv](experiment_archive/tables/A01_轨迹索引.csv) | 按 ID 查 300 条专家轨迹所属分区、动作类型、步数及 NPZ 路径。 |
| [A02_工况索引.csv](experiment_archive/tables/A02_工况索引.csv) | 定位闭环试验。用模型、种子、工况代码和计划时长联合筛选；7,636 行含重复观察截面。 |
| [A03_训练曲线.csv](experiment_archive/tables/A03_训练曲线.csv) | 按周期查训练和验证 MSE、学习率，适合重画曲线或核对最佳周期。 |
| [A04_历史口径.csv](experiment_archive/tables/A04_历史口径.csv) | 核对 36、34、32 条共同集合的排除 ID，解释同一 PID 历史 RMSE 的变化。 |

## 完整实验目录与图片

每个主题的 README 解释本组的实验设计、读图方式和依据。目录前缀是归档分类号，实验编号 EXP 见实验索引。完整图保存在对应目录的 `figures/` 内，文件名以 F 开头。

| 分类入口 | 适合查什么 |
|---|---|
| [01_environment/README.md](experiment_archive/01_environment/README.md) | 环境、上游版本、原始文件校验与历史备份。 |
| [02_dataset/README.md](experiment_archive/02_dataset/README.md) | 专家响应、数据划分、状态和控制量分布。 |
| [03_mlp_training/README.md](experiment_archive/03_mlp_training/README.md) | 基础 MLP 训练、离线预测、误差与极端样本。 |
| [04_closed_loop/README.md](experiment_archive/04_closed_loop/README.md) | 五类动作的独立闭环及 PID、MLP、LSTM 同工况比较。 |
| [05_ablation/README.md](experiment_archive/05_ablation/README.md) | 数据量、历史间隔、训练预算和种子波动。 |
| [06_generalization/README.md](experiment_archive/06_generalization/README.md) | 七类泛化测试、阶跃持续时间与正弦频率边界。 |
| [07_lstm/README.md](experiment_archive/07_lstm/README.md) | LSTM 窗口、原训与微调、同窗 MLP 对照。 |
| [08_convergence/README.md](experiment_archive/08_convergence/README.md) | 平台敏感性和工程分类。基础 MLP 曲线见 03。 |
| [09_robustness/README.md](experiment_archive/09_robustness/README.md) | 强扰动恢复、噪声、轴限幅与高度损失。 |
| [10_model_comparison/README.md](experiment_archive/10_model_comparison/README.md) | 拟合、跟踪、微调收益、参数量与计算成本。 |
| [11_failure_cases/README.md](experiment_archive/11_failure_cases/README.md) | 八组失效与成功对照，用于分析低损失下的闭环风险。 |
| [12_defense_demo/README.md](experiment_archive/12_defense_demo/README.md) | 现场启动、退出、排障及技术问答。 |

<details>
<summary>展开查 56 张完整实验图的用途与 PNG、PDF、SVG</summary>

| 原图号 | 图中展示的实验内容 | 文件格式 |
|---|---|---|
| F02-01 | 五类指令的轨迹数与样本量 | [PNG](experiment_archive/02_dataset/figures/F02-01.png) · [PDF](experiment_archive/02_dataset/figures/F02-01.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-01.svg) |
| F02-02 | PID 专家在五类指令下的姿态响应 | [PNG](experiment_archive/02_dataset/figures/F02-02.png) · [PDF](experiment_archive/02_dataset/figures/F02-02.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-02.svg) |
| F02-03 | 按完整轨迹分层划分 | [PNG](experiment_archive/02_dataset/figures/F02-03.png) · [PDF](experiment_archive/02_dataset/figures/F02-03.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-03.svg) |
| F02-04 | 姿态角的全量分布 | [PNG](experiment_archive/02_dataset/figures/F02-04.png) · [PDF](experiment_archive/02_dataset/figures/F02-04.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-04.svg) |
| F02-05 | 世界角速度的全量分布 | [PNG](experiment_archive/02_dataset/figures/F02-05.png) · [PDF](experiment_archive/02_dataset/figures/F02-05.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-05.svg) |
| F02-06 | 专家控制增量的全量分布 | [PNG](experiment_archive/02_dataset/figures/F02-06.png) · [PDF](experiment_archive/02_dataset/figures/F02-06.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-06.svg) |
| F02-07 | 轴限幅与电机饱和检查 | [PNG](experiment_archive/02_dataset/figures/F02-07.png) · [PDF](experiment_archive/02_dataset/figures/F02-07.pdf) · [SVG](experiment_archive/02_dataset/figures/F02-07.svg) |
| F03-01 | 基础 MLP 的训练损失与学习率 | [PNG](experiment_archive/03_mlp_training/figures/F03-01.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-01.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-01.svg) |
| F03-02 | 基础 MLP 最后 50 个验证周期 | [PNG](experiment_archive/03_mlp_training/figures/F03-02.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-02.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-02.svg) |
| F03-03 | 随机组合 #194 的专家动作与离线预测 | [PNG](experiment_archive/03_mlp_training/figures/F03-03.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-03.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-03.svg) |
| F03-04 | 随机组合 #194 的三轴预测误差 | [PNG](experiment_archive/03_mlp_training/figures/F03-04.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-04.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-04.svg) |
| F03-05 | 测试集的预测与专家标签 | [PNG](experiment_archive/03_mlp_training/figures/F03-05.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-05.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-05.svg) |
| F03-06 | 测试集三轴误差分布 | [PNG](experiment_archive/03_mlp_training/figures/F03-06.png) · [PDF](experiment_archive/03_mlp_training/figures/F03-06.pdf) · [SVG](experiment_archive/03_mlp_training/figures/F03-06.svg) |
| F04-01 | 初始镇定 · 工况 15 | [PNG](experiment_archive/04_closed_loop/figures/F04-01.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-01.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-01.svg) |
| F04-02 | 单轴阶跃 · 工况 46 | [PNG](experiment_archive/04_closed_loop/figures/F04-02.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-02.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-02.svg) |
| F04-03 | 多轴阶跃 · 工况 7 | [PNG](experiment_archive/04_closed_loop/figures/F04-03.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-03.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-03.svg) |
| F04-04 | 正弦跟踪 · 工况 203 | [PNG](experiment_archive/04_closed_loop/figures/F04-04.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-04.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-04.svg) |
| F04-05 | 随机组合 · 工况 194 | [PNG](experiment_archive/04_closed_loop/figures/F04-05.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-05.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-05.svg) |
| F04-06 | 三种控制器的正弦响应 · 工况 203 | [PNG](experiment_archive/04_closed_loop/figures/F04-06.png) · [PDF](experiment_archive/04_closed_loop/figures/F04-06.pdf) · [SVG](experiment_archive/04_closed_loop/figures/F04-06.svg) |
| F05-01 | 训练轨迹数量对离线与闭环误差的影响 | [PNG](experiment_archive/05_ablation/figures/F05-01.png) · [PDF](experiment_archive/05_ablation/figures/F05-01.pdf) · [SVG](experiment_archive/05_ablation/figures/F05-01.svg) |
| F05-02 | 历史间隔与重复当前帧对照 | [PNG](experiment_archive/05_ablation/figures/F05-02.png) · [PDF](experiment_archive/05_ablation/figures/F05-02.pdf) · [SVG](experiment_archive/05_ablation/figures/F05-02.svg) |
| F05-03 | 各配置在不同训练种子下的离线误差 | [PNG](experiment_archive/05_ablation/figures/F05-03.png) · [PDF](experiment_archive/05_ablation/figures/F05-03.pdf) · [SVG](experiment_archive/05_ablation/figures/F05-03.svg) |
| F06-01 | 七类泛化工况达标率（%） | [PNG](experiment_archive/06_generalization/figures/F06-01.png) · [PDF](experiment_archive/06_generalization/figures/F06-01.pdf) · [SVG](experiment_archive/06_generalization/figures/F06-01.svg) |
| F06-02 | 固定泛化集的达标率与完整率 | [PNG](experiment_archive/06_generalization/figures/F06-02.png) · [PDF](experiment_archive/06_generalization/figures/F06-02.pdf) · [SVG](experiment_archive/06_generalization/figures/F06-02.svg) |
| F06-03 | 大阶跃持续时间与达标率 | [PNG](experiment_archive/06_generalization/figures/F06-03.png) · [PDF](experiment_archive/06_generalization/figures/F06-03.pdf) · [SVG](experiment_archive/06_generalization/figures/F06-03.svg) |
| F06-04 | 正弦频率与跟踪误差 | [PNG](experiment_archive/06_generalization/figures/F06-04.png) · [PDF](experiment_archive/06_generalization/figures/F06-04.pdf) · [SVG](experiment_archive/06_generalization/figures/F06-04.svg) |
| F07-01 | LSTM-5 的原始训练与首次微调 | [PNG](experiment_archive/07_lstm/figures/F07-01.png) · [PDF](experiment_archive/07_lstm/figures/F07-01.pdf) · [SVG](experiment_archive/07_lstm/figures/F07-01.svg) |
| F07-02 | LSTM-10 的原始训练与首次微调 | [PNG](experiment_archive/07_lstm/figures/F07-02.png) · [PDF](experiment_archive/07_lstm/figures/F07-02.pdf) · [SVG](experiment_archive/07_lstm/figures/F07-02.svg) |
| F07-03 | LSTM-25 的原始训练与首次微调 | [PNG](experiment_archive/07_lstm/figures/F07-03.png) · [PDF](experiment_archive/07_lstm/figures/F07-03.pdf) · [SVG](experiment_archive/07_lstm/figures/F07-03.svg) |
| F07-04 | LSTM 窗口长度与微调前后表现 | [PNG](experiment_archive/07_lstm/figures/F07-04.png) · [PDF](experiment_archive/07_lstm/figures/F07-04.pdf) · [SVG](experiment_archive/07_lstm/figures/F07-04.svg) |
| F07-05 | 相同五帧历史与 600 周期预算下的结构对照 | [PNG](experiment_archive/07_lstm/figures/F07-05.png) · [PDF](experiment_archive/07_lstm/figures/F07-05.pdf) · [SVG](experiment_archive/07_lstm/figures/F07-05.svg) |
| F08-01 | LSTM-10 通过原严格判据的训练实例 | [PNG](experiment_archive/08_convergence/figures/F08-01.png) · [PDF](experiment_archive/08_convergence/figures/F08-01.pdf) · [SVG](experiment_archive/08_convergence/figures/F08-01.svg) |
| F08-02 | 三种历史窗口的验证误差 | [PNG](experiment_archive/08_convergence/figures/F08-02.png) · [PDF](experiment_archive/08_convergence/figures/F08-02.pdf) · [SVG](experiment_archive/08_convergence/figures/F08-02.svg) |
| F08-03 | 平台判据敏感性 · 满足改善率条件的模型数 | [PNG](experiment_archive/08_convergence/figures/F08-03.png) · [PDF](experiment_archive/08_convergence/figures/F08-03.pdf) · [SVG](experiment_archive/08_convergence/figures/F08-03.svg) |
| F08-04 | 60 份正式记录的工程分类 · 数量（份） | [PNG](experiment_archive/08_convergence/figures/F08-04.png) · [PDF](experiment_archive/08_convergence/figures/F08-04.pdf) · [SVG](experiment_archive/08_convergence/figures/F08-04.svg) |
| F09-01 | 终止条件与观察时长对强脉冲恢复率的影响 | [PNG](experiment_archive/09_robustness/figures/F09-01.png) · [PDF](experiment_archive/09_robustness/figures/F09-01.pdf) · [SVG](experiment_archive/09_robustness/figures/F09-01.svg) |
| F09-02 | 分强度的双方向恢复结果 | [PNG](experiment_archive/09_robustness/figures/F09-02.png) · [PDF](experiment_archive/09_robustness/figures/F09-02.pdf) · [SVG](experiment_archive/09_robustness/figures/F09-02.svg) |
| F09-03 | 观测噪声对动作变化和轴限幅的影响 | [PNG](experiment_archive/09_robustness/figures/F09-03.png) · [PDF](experiment_archive/09_robustness/figures/F09-03.pdf) · [SVG](experiment_archive/09_robustness/figures/F09-03.svg) |
| F09-04 | 外力矩撤除后的姿态恢复过程 | [PNG](experiment_archive/09_robustness/figures/F09-04.png) · [PDF](experiment_archive/09_robustness/figures/F09-04.pdf) · [SVG](experiment_archive/09_robustness/figures/F09-04.svg) |
| F09-05 | 姿态回正后仍可能持续掉高 | [PNG](experiment_archive/09_robustness/figures/F09-05.png) · [PDF](experiment_archive/09_robustness/figures/F09-05.pdf) · [SVG](experiment_archive/09_robustness/figures/F09-05.svg) |
| F10-01 | 学习控制器的离线拟合误差 | [PNG](experiment_archive/10_model_comparison/figures/F10-01.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-01.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-01.svg) |
| F10-02 | PID 与学习控制器的常规跟踪误差 | [PNG](experiment_archive/10_model_comparison/figures/F10-02.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-02.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-02.svg) |
| F10-03 | 同一种子微调前后，离线与闭环的误差各降低多少 | [PNG](experiment_archive/10_model_comparison/figures/F10-03.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-03.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-03.svg) |
| F10-04 | 反例 · 更低的离线误差伴随更少的成功工况 | [PNG](experiment_archive/10_model_comparison/figures/F10-04.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-04.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-04.svg) |
| F10-05 | 串行回放的网络推理与控制计算耗时 | [PNG](experiment_archive/10_model_comparison/figures/F10-05.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-05.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-05.svg) |
| F10-06 | 窗口长度和网络参数量 | [PNG](experiment_archive/10_model_comparison/figures/F10-06.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-06.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-06.svg) |
| F10-07 | 串行控制耗时与 240 Hz 周期预算 | [PNG](experiment_archive/10_model_comparison/figures/F10-07.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-07.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-07.svg) |
| F10-08 | 离线精度、强扰动恢复与控制计算成本 | [PNG](experiment_archive/10_model_comparison/figures/F10-08.png) · [PDF](experiment_archive/10_model_comparison/figures/F10-08.pdf) · [SVG](experiment_archive/10_model_comparison/figures/F10-08.svg) |
| F11-168 | 正弦跟踪超出误差门槛 · 168 | [PNG](experiment_archive/11_failure_cases/figures/F11-168.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-168.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-168.svg) |
| F11-194 | 首次动作反号后仍达标 · 194 | [PNG](experiment_archive/11_failure_cases/figures/F11-194.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-194.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-194.svg) |
| F11-5007 | 大阶跃下提前越界 · 5007 | [PNG](experiment_archive/11_failure_cases/figures/F11-5007.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5007.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5007.svg) |
| F11-5011 | 强脉冲后回正与掉高 · 5011 | [PNG](experiment_archive/11_failure_cases/figures/F11-5011.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5011.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5011.svg) |
| F11-5019 | 强联合噪声下的动作波动 · 5019 | [PNG](experiment_archive/11_failure_cases/figures/F11-5019.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5019.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5019.svg) |
| F11-5022 | 微调后新增 Pitch 越界 · 5022 | [PNG](experiment_archive/11_failure_cases/figures/F11-5022.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5022.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5022.svg) |
| F11-5023 | 大初偏下新增 Pitch 越界 · 5023 | [PNG](experiment_archive/11_failure_cases/figures/F11-5023.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5023.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5023.svg) |
| F11-5026 | 反向大阶跃下提前越界 · 5026 | [PNG](experiment_archive/11_failure_cases/figures/F11-5026.png) · [PDF](experiment_archive/11_failure_cases/figures/F11-5026.pdf) · [SVG](experiment_archive/11_failure_cases/figures/F11-5026.svg) |

</details>

<details>
<summary>展开查 20 张精选图与完整图号的对应关系</summary>

| 精选文件名 | 完整图号与用途 | 组员版 | 归档版 |
|---|---|---|---|
| 01_数据集构成 | F02-01 · 五类指令的轨迹数与样本量 | [PNG](team_delivery/figures_selected/01_数据集构成.png) · [PDF](team_delivery/figures_selected/01_数据集构成.pdf) · [SVG](team_delivery/figures_selected/01_数据集构成.svg) | [PNG](experiment_archive/figures_selected/01_数据集构成.png) · [PDF](experiment_archive/figures_selected/01_数据集构成.pdf) · [SVG](experiment_archive/figures_selected/01_数据集构成.svg) |
| 02_典型PID专家轨迹 | F02-02 · PID 专家在五类指令下的姿态响应 | [PNG](team_delivery/figures_selected/02_典型PID专家轨迹.png) · [PDF](team_delivery/figures_selected/02_典型PID专家轨迹.pdf) · [SVG](team_delivery/figures_selected/02_典型PID专家轨迹.svg) | [PNG](experiment_archive/figures_selected/02_典型PID专家轨迹.png) · [PDF](experiment_archive/figures_selected/02_典型PID专家轨迹.pdf) · [SVG](experiment_archive/figures_selected/02_典型PID专家轨迹.svg) |
| 03_基础MLP训练收敛 | F03-01 · 基础 MLP 的训练损失与学习率 | [PNG](team_delivery/figures_selected/03_基础MLP训练收敛.png) · [PDF](team_delivery/figures_selected/03_基础MLP训练收敛.pdf) · [SVG](team_delivery/figures_selected/03_基础MLP训练收敛.svg) | [PNG](experiment_archive/figures_selected/03_基础MLP训练收敛.png) · [PDF](experiment_archive/figures_selected/03_基础MLP训练收敛.pdf) · [SVG](experiment_archive/figures_selected/03_基础MLP训练收敛.svg) |
| 04_MLP控制量预测 | F03-03 · 随机组合 #194 的专家动作与离线预测 | [PNG](team_delivery/figures_selected/04_MLP控制量预测.png) · [PDF](team_delivery/figures_selected/04_MLP控制量预测.pdf) · [SVG](team_delivery/figures_selected/04_MLP控制量预测.svg) | [PNG](experiment_archive/figures_selected/04_MLP控制量预测.png) · [PDF](experiment_archive/figures_selected/04_MLP控制量预测.pdf) · [SVG](experiment_archive/figures_selected/04_MLP控制量预测.svg) |
| 05_姿态镇定 | F04-01 · 初始镇定 · 工况 15 | [PNG](team_delivery/figures_selected/05_姿态镇定.png) · [PDF](team_delivery/figures_selected/05_姿态镇定.pdf) · [SVG](team_delivery/figures_selected/05_姿态镇定.svg) | [PNG](experiment_archive/figures_selected/05_姿态镇定.png) · [PDF](experiment_archive/figures_selected/05_姿态镇定.pdf) · [SVG](experiment_archive/figures_selected/05_姿态镇定.svg) |
| 06_单轴阶跃 | F04-02 · 单轴阶跃 · 工况 46 | [PNG](team_delivery/figures_selected/06_单轴阶跃.png) · [PDF](team_delivery/figures_selected/06_单轴阶跃.pdf) · [SVG](team_delivery/figures_selected/06_单轴阶跃.svg) | [PNG](experiment_archive/figures_selected/06_单轴阶跃.png) · [PDF](experiment_archive/figures_selected/06_单轴阶跃.pdf) · [SVG](experiment_archive/figures_selected/06_单轴阶跃.svg) |
| 07_多轴阶跃 | F04-03 · 多轴阶跃 · 工况 7 | [PNG](team_delivery/figures_selected/07_多轴阶跃.png) · [PDF](team_delivery/figures_selected/07_多轴阶跃.pdf) · [SVG](team_delivery/figures_selected/07_多轴阶跃.svg) | [PNG](experiment_archive/figures_selected/07_多轴阶跃.png) · [PDF](experiment_archive/figures_selected/07_多轴阶跃.pdf) · [SVG](experiment_archive/figures_selected/07_多轴阶跃.svg) |
| 08_正弦跟踪 | F04-04 · 正弦跟踪 · 工况 203 | [PNG](team_delivery/figures_selected/08_正弦跟踪.png) · [PDF](team_delivery/figures_selected/08_正弦跟踪.pdf) · [SVG](team_delivery/figures_selected/08_正弦跟踪.svg) | [PNG](experiment_archive/figures_selected/08_正弦跟踪.png) · [PDF](experiment_archive/figures_selected/08_正弦跟踪.pdf) · [SVG](experiment_archive/figures_selected/08_正弦跟踪.svg) |
| 09_数据量消融 | F05-01 · 训练轨迹数量对离线与闭环误差的影响 | [PNG](team_delivery/figures_selected/09_数据量消融.png) · [PDF](team_delivery/figures_selected/09_数据量消融.pdf) · [SVG](team_delivery/figures_selected/09_数据量消融.svg) | [PNG](experiment_archive/figures_selected/09_数据量消融.png) · [PDF](experiment_archive/figures_selected/09_数据量消融.pdf) · [SVG](experiment_archive/figures_selected/09_数据量消融.svg) |
| 10_历史输入消融 | F05-02 · 历史间隔与重复当前帧对照 | [PNG](team_delivery/figures_selected/10_历史输入消融.png) · [PDF](team_delivery/figures_selected/10_历史输入消融.pdf) · [SVG](team_delivery/figures_selected/10_历史输入消融.svg) | [PNG](experiment_archive/figures_selected/10_历史输入消融.png) · [PDF](experiment_archive/figures_selected/10_历史输入消融.pdf) · [SVG](experiment_archive/figures_selected/10_历史输入消融.svg) |
| 11_LSTM收敛复查 | F08-01 · LSTM-10 通过原严格判据的训练实例 | [PNG](team_delivery/figures_selected/11_LSTM收敛复查.png) · [PDF](team_delivery/figures_selected/11_LSTM收敛复查.pdf) · [SVG](team_delivery/figures_selected/11_LSTM收敛复查.svg) | [PNG](experiment_archive/figures_selected/11_LSTM收敛复查.png) · [PDF](experiment_archive/figures_selected/11_LSTM收敛复查.pdf) · [SVG](experiment_archive/figures_selected/11_LSTM收敛复查.svg) |
| 12_离线精度 | F10-01 · 学习控制器的离线拟合误差 | [PNG](team_delivery/figures_selected/12_离线精度.png) · [PDF](team_delivery/figures_selected/12_离线精度.pdf) · [SVG](team_delivery/figures_selected/12_离线精度.svg) | [PNG](experiment_archive/figures_selected/12_离线精度.png) · [PDF](experiment_archive/figures_selected/12_离线精度.pdf) · [SVG](experiment_archive/figures_selected/12_离线精度.svg) |
| 13_常规闭环精度 | F10-02 · PID 与学习控制器的常规跟踪误差 | [PNG](team_delivery/figures_selected/13_常规闭环精度.png) · [PDF](team_delivery/figures_selected/13_常规闭环精度.pdf) · [SVG](team_delivery/figures_selected/13_常规闭环精度.svg) | [PNG](experiment_archive/figures_selected/13_常规闭环精度.png) · [PDF](experiment_archive/figures_selected/13_常规闭环精度.pdf) · [SVG](experiment_archive/figures_selected/13_常规闭环精度.svg) |
| 14_泛化通过率 | F06-02 · 固定泛化集的达标率与完整率 | [PNG](team_delivery/figures_selected/14_泛化通过率.png) · [PDF](team_delivery/figures_selected/14_泛化通过率.pdf) · [SVG](team_delivery/figures_selected/14_泛化通过率.svg) | [PNG](experiment_archive/figures_selected/14_泛化通过率.png) · [PDF](experiment_archive/figures_selected/14_泛化通过率.pdf) · [SVG](experiment_archive/figures_selected/14_泛化通过率.svg) |
| 15_强扰动恢复 | F09-01 · 终止条件与观察时长对强脉冲恢复率的影响 | [PNG](team_delivery/figures_selected/15_强扰动恢复.png) · [PDF](team_delivery/figures_selected/15_强扰动恢复.pdf) · [SVG](team_delivery/figures_selected/15_强扰动恢复.svg) | [PNG](experiment_archive/figures_selected/15_强扰动恢复.png) · [PDF](experiment_archive/figures_selected/15_强扰动恢复.pdf) · [SVG](experiment_archive/figures_selected/15_强扰动恢复.svg) |
| 16_观测噪声影响 | F09-03 · 观测噪声对动作变化和轴限幅的影响 | [PNG](team_delivery/figures_selected/16_观测噪声影响.png) · [PDF](team_delivery/figures_selected/16_观测噪声影响.pdf) · [SVG](team_delivery/figures_selected/16_观测噪声影响.svg) | [PNG](experiment_archive/figures_selected/16_观测噪声影响.png) · [PDF](experiment_archive/figures_selected/16_观测噪声影响.pdf) · [SVG](experiment_archive/figures_selected/16_观测噪声影响.svg) |
| 17_离线与闭环收益 | F10-03 · 同一种子微调前后，离线与闭环的误差各降低多少 | [PNG](team_delivery/figures_selected/17_离线与闭环收益.png) · [PDF](team_delivery/figures_selected/17_离线与闭环收益.pdf) · [SVG](team_delivery/figures_selected/17_离线与闭环收益.svg) | [PNG](experiment_archive/figures_selected/17_离线与闭环收益.png) · [PDF](experiment_archive/figures_selected/17_离线与闭环收益.pdf) · [SVG](experiment_archive/figures_selected/17_离线与闭环收益.svg) |
| 18_典型越界 | F11-5022 · 微调后新增 Pitch 越界 · 5022 | [PNG](team_delivery/figures_selected/18_典型越界.png) · [PDF](team_delivery/figures_selected/18_典型越界.pdf) · [SVG](team_delivery/figures_selected/18_典型越界.svg) | [PNG](experiment_archive/figures_selected/18_典型越界.png) · [PDF](experiment_archive/figures_selected/18_典型越界.pdf) · [SVG](experiment_archive/figures_selected/18_典型越界.svg) |
| 19_计算成本 | F10-05 · 串行回放的网络推理与控制计算耗时 | [PNG](team_delivery/figures_selected/19_计算成本.png) · [PDF](team_delivery/figures_selected/19_计算成本.pdf) · [SVG](team_delivery/figures_selected/19_计算成本.svg) | [PNG](experiment_archive/figures_selected/19_计算成本.png) · [PDF](experiment_archive/figures_selected/19_计算成本.pdf) · [SVG](experiment_archive/figures_selected/19_计算成本.svg) |
| 20_性能综合比较 | F10-08 · 离线精度、强扰动恢复与控制计算成本 | [PNG](team_delivery/figures_selected/20_性能综合比较.png) · [PDF](team_delivery/figures_selected/20_性能综合比较.pdf) · [SVG](team_delivery/figures_selected/20_性能综合比较.svg) | [PNG](experiment_archive/figures_selected/20_性能综合比较.png) · [PDF](experiment_archive/figures_selected/20_性能综合比较.pdf) · [SVG](experiment_archive/figures_selected/20_性能综合比较.svg) |

</details>

**典型失败案例**　[组员版案例手册](team_delivery/failure_cases/README.md)可独立阅读，[完整案例手册](experiment_archive/11_failure_cases/README.md)配套矢量图。下表列出组员版中每个案例对应的图片。5022 直接复用精选 18，5011 另配高度曲线。

<details>
<summary>展开查案例图及适合回答的问题</summary>

| 图片 | 案例要点 |
|---|---|
| [18_典型越界.png](team_delivery/figures_selected/18_典型越界.png) | 微调后大初偏回零从达标变为 Pitch 越界。 |
| [F11-5023.png](team_delivery/failure_cases/figures/F11-5023.png) | 另一组更大初偏，同种子新增越界。 |
| [F11-168.png](team_delivery/failure_cases/figures/F11-168.png) | PID 与 MLP 都跑满，但均超过连续跟踪误差门槛。 |
| [F11-194.png](team_delivery/failure_cases/figures/F11-194.png) | 首帧 Pitch 动作反号，闭环仍达标。 |
| [F11-5007.png](team_delivery/failure_cases/figures/F11-5007.png) | 正向大阶跃下 Roll 提前越界。 |
| [F11-5026.png](team_delivery/failure_cases/figures/F11-5026.png) | 反向大阶跃下微调前后停止时刻的差异。 |
| [F11-5011.png](team_delivery/failure_cases/figures/F11-5011.png) | 强脉冲后的姿态与控制量变化。 |
| [F09-05.png](team_delivery/failure_cases/figures/F09-05.png) | 同一脉冲下姿态回正后高度仍下降。 |
| [F11-5019.png](team_delivery/failure_cases/figures/F11-5019.png) | 强联合噪声下的控制量波动。 |

</details>

## 现场演示、来源核查和脚本

| 演示文件 | 用途 |
|---|---|
| [DEMO_GUIDE.md](experiment_archive/12_defense_demo/DEMO_GUIDE.md) | 查环境、模型、动作、启动命令、GUI 故障处理与离线看图方法。 |
| [DEFENSE_QA.md](experiment_archive/12_defense_demo/DEFENSE_QA.md) | 45 道技术问答，按问题查现场短答与证据。 |
| [demo.sh](experiment_archive/12_defense_demo/demo.sh) | 在完整仓库中加载已有权重，启动 PID、MLP 或 LSTM 单次演示。普通读者不需要执行。 |
| [DEMO_CHECK.csv](experiment_archive/12_defense_demo/DEMO_CHECK.csv) | 核对 7 次短演示的模式、步数、权重哈希及相对历史轨迹的数值差异。 |

运行仿真需保留完整 Git 仓库，按仓库根目录 README.md 配置 Python 环境。仅复制本文件夹可阅读成果，但无法单独启动仿真。

<details>
<summary>展开查环境备份、原始资料清单和归档脚本</summary>

| 环境与来源文件 | 用途 |
|---|---|
| [DOCUMENTS.csv](experiment_archive/01_environment/DOCUMENTS.csv) | 归档时查阅的 26 份项目文档、章节和摘要值，便于定位历史阶段说明。 |
| [ORIGINAL_FIGURES.csv](experiment_archive/01_environment/ORIGINAL_FIGURES.csv) | 113 张历史 PNG 的路径、尺寸和摘要值，用于核对来源。 |
| [SHA256.csv](experiment_archive/01_environment/SHA256.csv) | 实验机原文件的路径、字节数和校验值。可核对文件，不包含实际轨迹数组。 |
| [PROJECT_SUMMARY.before.md.txt](experiment_archive/01_environment/PROJECT_SUMMARY.before.md.txt) | 更新前的总结备份，仅供历史对照。引用最终结论请用本层 PROJECT_SUMMARY.md。 |

脚本位于 `experiment_archive/scripts/`。查结果无需运行。完整审计和重建依赖实验机上的原始文件，重建脚本会写入生成目录。

| 脚本与索引 | 用途 |
|---|---|
| [README.md](experiment_archive/scripts/README.md) | 查依赖、只读核验和重建步骤。 |
| [inventory.py](experiment_archive/scripts/inventory.py) | 创建或核对原项目文件清单和 SHA-256。 |
| [data.py](experiment_archive/scripts/data.py) | 定义数据路径、模型命名、工况筛选、共同完整集合和聚合方式。 |
| [tables.py](experiment_archive/scripts/tables.py) | 由历史记录统计 18 张主表，写入工作簿与 CSV。 |
| [figures.py](experiment_archive/scripts/figures.py) | 重画完整图谱中的 56 张实验图，使用 F 图号。答辩六图单独整理。 |
| [figures.psv](experiment_archive/scripts/figures.psv) | 按竖线分隔的 56 张图索引，字段依次为图号、图名、路径、数据来源、读图提示。 |
| [catalog.py](experiment_archive/scripts/catalog.py) | 生成分类说明、索引、精选图解、案例手册、组员副本及附表。 |
| [audit.py](experiment_archive/scripts/audit.py) | 读取原始数组，核验训练记录、权重与闭环评分。 |
| [check.py](experiment_archive/scripts/check.py) | 检查链接、表格和图像格式，支持仓库交付检查。 |

</details>
