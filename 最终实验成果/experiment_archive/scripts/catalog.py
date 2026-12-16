"""从归档表和图谱生成索引、图注、失败案例与独立交付副本。"""
from data import *
import shutil
U=Path('team_delivery');U.mkdir(exist_ok=True)
def write(p,t):
 p.parent.mkdir(exist_ok=True,parents=True);p.write_text(t.replace(chr(167),chr(96)).strip()+'\n')
def cp(p,q):
 q.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,q)
fig={k:(t,p,s,n) for k,t,p,s,n in [l.split('|') for l in (A/'scripts/figures.psv').read_text().splitlines()]}
assert len(fig)==56
def link(root,n,pre=''):
 p=next(T.glob(f'{n:02d}_*.csv'))
 return f'[T{n:02d} {p.stem[3:]}]({pre}tables/{p.name})'
F=A/'11_failure_cases'
explain={
168:'连续正弦，4 s。PID 和基础 MLP 的跟踪 RMSE 为 5.2531° 和 5.2570°，都超过 5°。两者都完整运行，Roll、Yaw 存在相位滞后。共同响应速度可能是限制，不能只归因于网络。',
194:'随机组合，4 s。首帧 Pitch 的 PID 动作为 −1883.02，基础 MLP 为 +1114.32 ΔPWM。Pitch 响应最大相差约 0.177°，两者全程均达标。这是局部预测错误的反例，不能把单帧反号等同于闭环失败。',
5007:'四段三轴大阶跃，首段 (+23,−21,+42)°，每段 0.75 s。PID 跑满但段尾未达标。LSTM-25 两次在首次切换前 Roll 超 45°，微调提前 15 步。可能与训练外幅度有关。微调 LSTM-10 种子 16 同样在本工况新增越界。',
5026:'与 5007 整体反向。PID 跑满但未达标。LSTM-25 的 Roll 越界时间由 1.50417 提前至 1.44167 s，提前 62.5 ms。指令方向和切换时序可能影响风险，现有两条不足以解耦。',
5022:'大初偏回零，1.25 s。PID 与原训 LSTM-25 均达标。微调后第 127 步 Pitch 到 −45.185°，首次越过下界。初值已超训练逐轴范围，不能把截短区间的 RMSE 当作全程成绩。',
5023:'更大初偏回零，1.25 s。PID 和原训模型成功，微调第 115 步 Pitch 到 −45.234°。同种子离线平均误差与最大误差都下降，仍未避免越界。未验证具体内部状态或哪一帧误差导致后续失稳。',
5011:'使用扩展协议 relaxed_5011_1.9，+X 方向 1.9 mN·m，放宽 5 s。PID 末高 1.540 m。两份 LSTM-25 终止时三轴偏差约在 0.003° 内，却因高度低于 0.2 m 判失败。公共推力不反馈垂向速度，可能无法及时消除下落动量。',
5019:'使用 noise_5019_N3，高等级联合噪声为 0.30° 和 0.15 rad/s。PID、基础 MLP、微调 LSTM-10 的相邻动作差 RMS 约 5037、2932、1549 ΔPWM。PID 跑满却未满足阶跃段尾条件。角度差分放大高频噪声与 RatePID 诊断一致，不能推广为神经网络普遍抗噪。'}
fails='# 失败与对照案例手册\n\n'+link(A,15,'../')+' · [项目总结](../PROJECT_SUMMARY.md)\n\n每次从 (0,0,2) m 静止起步。左列为步后真实姿态与目标，右列为实际控制动作，叉号代表终止。角度评分用步前值，终止用步后值。仅显示实际运行区间，未延长失败曲线。原始文件路径见表 T15。\n\n'
fails+='''## 为什么开环损失更低，闭环仍可能发散？

**直接证据**　LSTM-25 种子 20261216 首次微调后，最佳标准化验证 MSE 从 0.009237 降至 0.007462，测试动作 RMSE 从 43.36 降至 38.40 ΔPWM，最大绝对误差从 2429.60 降至 2300.04 ΔPWM。常规 RMSE 也从 4.61431° 降至 4.61330°。但泛化通过数从 26/38 变成 24/38，完整数从 34/38 降至 32/38。#5022 和 #5023 原本通过，微调后都越过 Pitch 下界。放宽 5 s 的强扰动恢复另从 13/16 变为 12/16。

**解释边界**　测试平均损失主要反映专家常访问的状态，测试最大误差也只覆盖有限样本。网络一旦自行控制，偏差可能经动力学反馈改变后续输入，形成分布偏移与误差累积。较大初偏在训练样本中缺少覆盖。有限滑窗未必能重建差分和积分历史。轴限幅会限制单步纠偏；电机饱和也可能约束执行，但这两条微调失败中没有 PWM 或 RPM 裁剪，不能将它归为实测原因。姿态回正与维持高度还需要分别判断。上述机制是可能解释，越界后仿真停止，无法判定更长时间的发散行为。

'''
for i,xs in sorted(failsets(),key=lambda it:[5022,5023,5007,5026,168,194,5011,5019].index(it[0])):
 k=f'F11-{i}';y=np.rad2deg(np.load(xs[0].src)['state'][0,7:10])
 fails+=f'## {fig[k][0]}\n\n初始 Roll、Pitch、Yaw 为 ({y[0]:.2f}, {y[1]:.2f}, {y[2]:.2f})°。'+explain[i]+'\n\n|控制器|种子|实跑 (s)|结果|轴限幅率|末高 (m)|\n|---|---|---:|---|---:|---:|\n'
 for x in xs:
  why='高度越界' if x.low_z else '姿态越界' if not x.complete else '达标' if x.success else '完整未达标'
  fails+=f'|{x.m}|{x.seed or "确定性"}|{x.actual_s:.5f}|{why}|{x.clip_pct:.2f}%|{x.z_end_m:.3f}|\n'
 fails+=f'\n![{k}](figures/{k}.png)\n\n'
 if i==5011:fails+='![F09-05 高度](../09_robustness/figures/F09-05.png)\n\n'
write(F/'README.md',fails)
sel=[
('02-01','数据集构成','比较激励权重。横轴为五类动作，左右纵轴依次为轨迹数和帧数，颜色按动作区分。','PID，专家种子 42000–42299','五类各 60 条，镇定 18000 帧，正弦和随机各 57600 帧。','等轨迹数未实现等帧数，长轨迹在逐帧损失中占比更高。','帧数不等于独立重复数。'),
('02-02','典型PID专家轨迹','查看激励形态。横轴为仿真秒，纵轴是姿态角度，蓝实、橙虚、绿点划分别为 Roll、Pitch、Yaw。','PID，种子为 42000 加行内 ID','15、46、7、203、194 五条时长为 1.25、3、3、4、4 秒。','五类激励覆盖回零、切换与连续变化。','仅展示实际响应，纵轴范围随行变化。'),
('03-01','基础MLP训练收敛','核对选模。横轴为验证周期，蓝色训练和橙色验证为标准化 MSE，绿色为学习率，竖线标最佳点。','基础 MLP，20261214','240 周期中第 211 周期最低 0.056031，末轮 0.056062。','末段局部趋稳，工程分类 B。','上图使用对数轴，未证明充分收敛。'),
('03-03','MLP控制量预测','检查单步模仿。横轴为秒，纵轴为三轴 ΔPWM，蓝实线为专家，橙虚线为预测。','PID、基础 MLP，网络种子 20261214，专家 42194','首帧 Pitch 标签 −1883.02，预测 +1114.32 ΔPWM。','大部分动作相近，但存在局部反号。','同一专家输入上的离线预测，不能代替独立闭环。'),
*[(f'04-0{j+1}',title,'检查'+title+'。横轴为秒，纵轴为三轴角度，灰点线为目标、蓝实线为 PID、橙虚线为基础 MLP。','PID、基础 MLP，网络种子 20261214，工况 '+str(examples[j]),v,con,lim) for j,(title,v,con,lim) in enumerate([
('姿态镇定','联合调节时间为 0.4125 和 0.4083 s。','两者都能从初偏回到水平。','单条轨迹的先后顺序不能推广到全组。'),
('单轴阶跃','全程 RMSE 依次为 3.7761°、3.7783°。','两者均能跟踪 Roll 反向阶跃。','非指令轴纵轴很小，不能按图形振幅直接比较。'),
('多轴阶跃','全程 RMSE 依次为 6.4819°、6.5052°。','多轴同时换向时两者均达到各段尾窗标准。','阶跃按段尾评分，5° 门槛只适用于连续跟踪。'),
('正弦跟踪','两者 RMSE 为 4.3852° 和 4.3928°。','均达标，仍可见相位滞后。','另有 #168 两者均未达标。')])],
('05-01','数据量消融','控制更新上限，比较训练规模。横轴为子集，上图动作 ΔPWM，下图跟踪角度。蓝圆和橙方为 240 和 600 预算。','D25、D50、D100，三种子','240 预算的离线均值为 184.66、145.85、119.78 ΔPWM。','更多独立轨迹降低了离线误差均值，常规闭环差距小。','下图局部刻度。增大预算也改变调度与早停。'),
('05-02','历史输入消融','分离历史与容量。横轴是历史配置，上图动作 ΔPWM 下图角度。蓝圆和橙方为 240 和 600 预算。','D100、H5-S1/S5/S10/Repeat，三种子','240 预算相邻帧 85.01，重复帧 119.28 ΔPWM。','真实相邻历史改善拟合，扩大间隔没有持续受益。','窗口改变输入信息，不能推断学会了积分。'),
('08-01','LSTM收敛复查','检查局部平台。横轴为各阶段周期，上图蓝线验证 MSE、橙点最佳，下图橙线为学习率。','LSTM-10，20261214','原最佳 508，微调最佳 581。末双窗改善 0.338%、0.351%。','这是九个微调模型中唯一通过原严格判据者。','原训验证图为对数轴，微调重置优化器。'),
('10-01','离线精度','比较测试动作拟合。横轴 RMSE 为 ΔPWM，纵轴是模型。橙方 MLP、紫菱原训 LSTM、绿三角微调。','四组主 MLP 与六组 LSTM，三种子','D100-240 为 119.78，微调 LSTM-25 为 37.83 ΔPWM。','微调长窗组平均离线误差最低。','训练预算和历史长度不同。'),
('10-02','常规闭环精度','比较跟踪。横轴为角度 RMSE，纵轴为模型，蓝圆 PID、橙方 MLP、紫菱原训和绿三角微调 LSTM。','PID 与主要网络，三种子','PID 4.60970°，D100-240 为 4.62438°，微调 LSTM-25 为 4.61469°。','常规闭环精度接近，所有列出组每种子均达标 29/30。','点图使用局部刻度。基础单种子为 4.62083°。'),
('06-02','泛化通过率','区分达标与跑满。横轴为比例，纵轴为模型，蓝为达标、橙斜纹为完整。','PID、主要 MLP 与 LSTM，三种子','PID 24/38，基础 MLP 26/38，微调 LSTM-25 共 76/114。','完整运行不保证跟踪合格。','每种子分母固定 38，非真实事故概率。'),
('09-01','强扰动恢复','比较停止规则与时长。横轴为恢复率，纵轴为模型，蓝为严格 2 s、橙为放宽 2 s、绿为放宽 5 s。','PID 与主要学习模型，三种子','放宽 5 s 时 PID 16/16，D100-600 为 48/48，微调 LSTM-10 为 44/48。','恢复能力依赖观察时长和边界。','放宽 2 s 是同一条 5 s 仿真的前段。'),
('09-03','观测噪声影响','横轴为联合噪声等级，纵轴为动作差 RMS 和限幅率。蓝 PID、橙 D100-600、绿微调 LSTM-10、紫微调 LSTM-25。','PID 与图示三组网络，三种子','最高等级 PID 与微调 LSTM-10 的轴限幅率为 99.93% 和 6.09%。','联合噪声下控制输出波动存在明显差异。','每档只有两个变体，动作差含指令切换。'),
('10-03','离线与闭环收益','横轴为窗口组，蓝点为原训减微调。左右纵轴依次为动作 RMSE 降幅和跟踪 RMSE 降幅。','LSTM-5、10、25，三种子配对','LSTM-25 降低 4.30 ΔPWM 和 0.000454°。','继续优化离线拟合后，常规闭环改善很小。','分面单位不同，不可直接比较数值大小。'),
('11-5022','典型越界','横轴为秒，左侧角度、右侧 ΔPWM。灰为目标，蓝为 PID，橙虚为原训，绿点划为微调，叉号为终止。','PID、LSTM-25，20261216','离线 43.36→38.40 ΔPWM，却在 0.52917 s 越过 Pitch 下界。','原本成功的工况在微调后提前终止。','单种子反例，不能认定所有微调都会降低稳定性。'),
('10-05','计算成本','横轴为串行微秒，左推理右控制，纵轴为模型。蓝 PID、橙 MLP、紫原训和绿微调 LSTM。','PID 与主要网络，三种子','D100-240 控制均值 42.45 μs，微调 LSTM-25 为 128.78 μs。','推理以外还有输入组织和混控成本。','不含仿真、通信与显示，并发超期见 T18。'),
('10-08','性能综合比较','纵轴为配置，横轴依次为离线 ΔPWM、恢复百分比和控制微秒。橙方 MLP、绿三角微调 LSTM。','三组 MLP、三个微调窗口，三种子','D100-600 与微调 LSTM-25 离线 109.59 和 37.83，恢复 100% 和 81.25%。','拟合最佳组没有同时取得最高恢复率和最低成本。','独立量纲不应相加，恢复仅限放宽 5 s。')]
guide='# 精选图解 · 20 张\n\n每张图含 310 dpi PNG、矢量 PDF 与 SVG。三种子指 20261214、20261215、20261216，误差棒为种子间样本标准差，PID 是确定性参照。图号 F 沿用完整归档。T 对应[表目录](../EXPERIMENT_INDEX.md)，原项目路径为外部来源。\n\n'
selected={}
for j,(code,title,axis,who,v,con,lim) in enumerate(sel,1):
 k='F'+code;t,p,s,n=fig[k];stem=f'{j:02d}_{title}';selected[k]=stem+'.png'
 for ext in ['.png','.pdf','.svg']:cp((A/p).with_suffix(ext),A/'figures_selected'/(stem+ext))
 guide+=f'## {j:02d}　{title} · {k}\n\n[{stem}.png]({stem}.png) · [PDF]({stem}.pdf) · [SVG]({stem}.svg)\n\n![{t}]({stem}.png)\n\n{axis}\n\n- 模型与种子　{who}\n- 核心数据　{v}\n- 读图结论　{con}\n- 使用限制　{lim}\n- 取数位置　`{s}`\n\n> 图注　{t}。{con}\n\n'
write(A/'figures_selected/FIGURE_GUIDE.md',guide)

exps=[
('专家数据采集','检查覆盖和限幅','官方 PID','条数、帧数、限幅率',[1],['02-01','02-02'],'datasets/phase2/formal'),
('基础 MLP','验证单步模仿','PID、MLP #211','验证 MSE、动作 RMSE',[2,3,4,9],['03-01','03-03'],'results/phase3/{train,test}'),
('常规闭环','同参考独立反馈','PID、MLP','达标率、RMSE、调节时间',[10],['04-01','04-02','04-03','04-04'],'results/phase4/{formal,metrics}'),
('数据量消融','比较覆盖和预算','D25、D50、D100','两套预算误差',[5],['05-01'],'results/phase{5,5_extra}/stats'),
('历史消融','区分真实历史与参数量','H1、H5 各间隔与 Repeat','动作与跟踪误差',[6],['05-02'],'results/phase{5,5_extra}/runs'),
('泛化及动态边界','七类外推与时频扫描','PID、MLP、LSTM','通过、完整、共同32条RMSE',[11],['06-02'],'results/phase{5_extra,6_extra}/stats/cases.csv'),
('强扰动恢复','比较终止标准和观察时间','PID、主 MLP、LSTM','恢复数与完整数',[12],['09-01'],'results/phase{5_extra,6,6_extra}/runs'),
('观测噪声','分离角与速率噪声','PID、RatePID、主网络','动作差、限幅率',[13],['09-03'],'results/phase5_extra/noise_channels.csv 及 T13'),
('LSTM 窗口','比较近期信息跨度','LSTM-5、10、25','训练与离线误差',[7,9],['10-01'],'results/phase6/{train,offline}'),
('综合性能','对比控制收益与代价','PID、MLP、LSTM','常规精度与恢复率',[10,16],['10-02','10-08'],'results/phase6_extra/stats'),
('首次微调','同种子配对','LSTM 原训与微调','离线和闭环降幅',[7,9,10],['10-03'],'results/phase6_extra/{train,stats}'),
('收敛性复查','核验平台证据','全部60份','改善率、CV、类别',[8],['08-01'],'results/convergence_review/statistics'),
('计算性能','拆分串行与在线负载','PID、主网络','均值、P95/99、超期',[14,18],['10-05'],'results/phase{6,6_extra}/stats/{serial,live}.csv'),
('典型失效','辨别未达标、越界与掉高','PID、MLP、LSTM','终止时间与原因',[15],['11-5022'],'T15 各工况 NPZ')]
notes=[
'第一阶段用 48 Hz 官方位置示例验证安装，后续姿态实验 240 Hz。固定树、CPU 和软件版本详见总总结。SHA256.csv 从项目根编址，含字节数与文件摘要。PROJECT_SUMMARY.before.md.txt 为原总结原样备份，内部路径按原项目解释。归档时未改动原始环境。',
'EXP-01。先查 T01，再用 A01 连接轨迹 ID 和原项目 ep_XXXX.npz。限幅按任一轴逐帧计数，正式集与试采隔离。全量直方图仅用于描述，不参与归一化。',
'EXP-02。T04 的 D100-240 种子 20261214 为第 211 周期演示模型。测试预测和标签位于 results/phase3/test/predictions.npz。Loss 取未限幅标准化输出，误差图取反标准化限幅后预测。',
'EXP-03。五条来自第四阶段指定示例，三控制器图补入同工况首次微调 LSTM-10。所有响应来自各自状态，不使用专家状态回放。另见 11_failure_cases 的 168 和 194。',
'EXP-04、05。训练分区按整轨迹严格嵌套。每个预算分别比较，H1 复用 D100。误差棒为种子间样本标准差，单独种子分布见 F05-03。',
'EXP-06。固定集每种子 38 条。另测阶跃段长 0.75/1/1.25/1.5 秒与正弦 1.25 至 2.1 Hz。A02 中 step 与 sine 不计入固定泛化。共同32条排除 5007、5013、5022、5023、5026、5032。',
'EXP-09、11。窗口内共享权重，跨窗口不传隐藏状态，首帧填充。原训与首次微调为不同阶段的历史曲线，微调起点为原最佳点。T07 的继承原周期列给出配对关系。',
'EXP-12。基础完整曲线与局部尾窗见 F03-01、F03-02。敏感性图只改变复查阈值，不改变原结论。微调工程分类为 1A、2B、6C。原训与 MLP 的原严格判据不适用。',
'EXP-07、08。A02 中 relaxed 2 s 与 5 s 共享同一文件，不能重复计次。噪声 N1 角、N2 速率、N3 联合。动作相邻差 RMS 保留阶跃瞬态，轴限幅与 PWM 饱和分别解释。',
'EXP-10、13。主对照使用 D100、H5-S1 两预算和三个 LSTM 窗口。T14 为串行基准，T18 为仿真在线数据。各图独立物理量分别绘制，不构造混合单位总分。']
for i,n in enumerate(notes,1):
 p=next(A.glob(f'{i:02d}_*'))
 body=f'# {p.name[:2]}　'+['环境与来源','数据集','基础 MLP','常规闭环','消融实验','泛化实验','LSTM','收敛复查','鲁棒性','模型比较'][i-1]+'\n\n'+n+'\n\n[项目总结](../PROJECT_SUMMARY.md) · [总索引](../EXPERIMENT_INDEX.md) · [数据字典](../tables/README.md)\n\n'
 if i==1:body+='[原始文件校验表](SHA256.csv) · [原总结备份](PROJECT_SUMMARY.before.md.txt) · [文档清单](DOCUMENTS.csv) · [历史图像清单](ORIGINAL_FIGURES.csv)\n'
 if i==8:body+='[基础全程](../03_mlp_training/figures/F03-01.png) · [基础末段](../03_mlp_training/figures/F03-02.png)\n'
 for k,(title,path,s,note) in fig.items():
  if int(k[1:3])==i:body+=f'\n## {k}　{title}\n\n![{title}](figures/{k}.png)\n\n{note}。来源 §{s}§。 [PDF](figures/{k}.pdf) · [SVG](figures/{k}.svg)\n'
 write(p/'README.md',body)
write(A/'12_defense_demo/README.md','# 现场准备\n\n[演示操作卡](DEMO_GUIDE.md) · [启动脚本](demo.sh) · [45 道技术问答](DEFENSE_QA.md) · [失败案例](../11_failure_cases/README.md)')
for root in (A,U):
 team=root==U
 xlsx=('' if team else 'tables/')+'EXPERIMENT_RESULTS.xlsx'
 index=f'# 实验总索引\n\n[工作簿]({xlsx}) · [表格定义](tables/README.md) · [精选图解](figures_selected/FIGURE_GUIDE.md) · [失败对照]({"failure_cases" if team else "11_failure_cases"}/README.md) · [总结](PROJECT_SUMMARY.md)\n\nEXP 为 14 个研究问题，环境核验作为前置工作。T 为工作表和同号 CSV，F 为原图号。最后一列为原项目外部出处。\n\n|编号|实验|目的|对象|指标|结果|代表图|外部来源|\n|---|---|---|---|---|---|---|---|\n'
 for i,(title,aim,models,metric,tabs,plots,src) in enumerate(exps,1):
  links='、'.join(link(root,n) for n in tabs)
  pics='、'.join(f'[F{k}]('+(('figures_selected/'+selected['F'+k]) if team else fig['F'+k][1])+')' for k in plots)
  index+=f'|EXP-{i:02d}|{title}|{aim}|{models}|{metric}|{links}|{pics}|§{src}§|\n'
 index+='\n## 数据表与统计方法\n\n每张表均可独立取数。T17 说明原始出处，T16 额外列出答辩用的单种子对照。\n\n'
 for n in range(1,19):index+='- '+link(root,n)+'\n'
 if not team:
  index+='\n[环境与哈希](01_environment/README.md) · [统计脚本](scripts/tables.py) · [绘图脚本](scripts/figures.py) · [复核脚本](scripts/audit.py) · [现场演示](12_defense_demo/DEMO_GUIDE.md)\n\n## 全部图谱与来源\n\n|图号 / 浏览|矢量版|原始来源或表号|\n|---|---|---|\n'
  for k,(title,path,s,n) in fig.items():
   index+=f'|[{k} {title}]({path})|[PDF]({path[:-3]}pdf) · [SVG]({path[:-3]}svg)|§{s}§|\n'
  index+='\n## 分类浏览\n\n'+'\n'.join(f'- [{v.name}]({v.name}/README.md)' for v in sorted(A.glob('[01][0-9]_*')))
 else:index+='\n完整项目另有 56 张图。本包保留 20 张精选图、其余典型失效和高度诊断。未随包提供的图号与源码、NPZ 路径均为外部引用。'
 write(root/'EXPERIMENT_INDEX.md',index)
 intro='''# 取数与复算说明

T01 至 T18 各有一份 UTF-8 BOM CSV，与工作簿同名同列。按“口径”筛选单种子、三种子均值或样本标准差后再制图。样本标准差分母为 n−1。表内百分比在 CSV 是 0 至 1 的比例，Excel 使用百分数显示。不要把单种子、均值和 SD 三类行混合求和。空白代表不适用、有效窗口不足或未记录，PID 和 RatePID 无随机训练种子。权重路径、外部来源和 T15 完整归档相对路径均按原项目或完整归档解释。

- T04 与 T07 的最佳点训练 MSE 对应验证最低时刻，另列全程最小训练 MSE。周期 0 为微调起点评分，不计更新。T08 的拟合100 为末窗拟合变化百分比，CV 为实际验证损失标准差相对均值，历史最佳改善为 1−B末/B窗前。
- T09 的平均误差按全部帧和三轴统一计算。T10 的稳态为末 48 帧 RMSE，调节计有效段，Roll、Pitch、Yaw 列均为各轴 RMSE。
- T11 中“全部”每种子按 38 条评分，G01–G07 只用各自类别计划数。RMSE 按共同完整子集的帧数加权合并平方再开方。三种子计数均值允许小数。T12 每行明确分母，三种子合计按 48 次给出。单种子没有种子间 SD。协议外的空格不可推为失败。
- T13 的动作波动沿用三轴相邻差 RMS，另列时间标准差 RMS 辅助读图。T14 计算成本和 T18 在线计时测的是不同工作负载。T15 提前终止列对完整轨迹留空。T16 仅恢复计数三种子合计，其他计数为每种子均值。
- 模型后缀 240、600 表示预算上限，H5-S1 指间隔一步的五帧输入。原训与微调只在同模型同种子内部做配对。T17 记录统计来源。'''
 if not team:intro+='\n\n[A01 专家轨迹](A01_轨迹索引.csv) · [A02 工况](A02_工况索引.csv) · [A03 训练曲线](A03_训练曲线.csv) · [A04 历史口径](A04_历史口径.csv)\n\nA02 的 fixed 套件包含常规、泛化以及另列标称对照。step 的设置单位 s，sine 为 Hz，strict 和 relaxed 为 mN·m，noise 取通道代码。达标、完整和恢复均以 1 表示真，恢复及恢复时间只用于相应脉冲试验。模型、种子、代码和计划时长共同定位一行。'
 write(root/'tables/README.md',intro)
cp(T/'EXPERIMENT_RESULTS.xlsx',U/'EXPERIMENT_RESULTS.xlsx')
for p in T.glob('[01][0-9]_*.csv'):cp(p,U/'tables'/p.name)
for p in (A/'figures_selected').iterdir():cp(p,U/'figures_selected'/p.name)
for p in (F/'figures').glob('*.png'):
 if p.stem in selected:fails=fails.replace('](figures/'+p.name,'](../figures_selected/'+selected[p.stem])
 else:cp(p,U/'failure_cases/figures'/p.name)
cp(A/fig['F09-05'][1],U/'failure_cases/figures/F09-05.png')
write(U/'failure_cases/README.md',fails.replace('../09_robustness/figures/','figures/'))
for f in ['PROJECT_SUMMARY.md','KEY_RESULTS.md']:
 write(U/f,(A/f).read_text().replace('11_failure_cases/','failure_cases/'))
assert sha(A/'01_environment/PROJECT_SUMMARY.before.md.txt')==sha(Path('PROJECT_SUMMARY.md')) or Path('PROJECT_SUMMARY.md').read_text()==(A/'PROJECT_SUMMARY.md').read_text().replace('](','](experiment_archive/')
write(Path('PROJECT_SUMMARY.md'),(A/'PROJECT_SUMMARY.md').read_text().replace('](','](experiment_archive/'))
curves=[]
for x in tr.itertuples():
 d=history(x.history);d['m']=x.m;d['seed']=x.seed
 curves.append(d[['m','seed','cycle','train','val','lr']])
d=pd.concat(curves);d.columns='模型 种子 周期 训练标准化MSE 验证标准化MSE 学习率'.split()
d.to_csv(T/'A03_训练曲线.csv',encoding='utf-8-sig',index=False)
rows=[]
for file,extra in [(B/'individual.csv',[]),(R/'phase6/stats/closed.csv',[5007,5026]),(S/'closed.csv',[5007,5026,5022,5023])]:
 x=read(file).query("group=='PID' and label=='G'").iloc[0];omit=[5013,5032]+extra
 val=pooled(gen[(gen.m=='PID')&~gen.id.isin(omit)])
 assert np.isclose(val,x.rmse)
 rows.append([str(file),x.cases,x.passed,x.complete_count,x.matched,str(sorted(omit)),val])
pd.DataFrame(rows,columns='来源 计划条 通过条 完整条 共同条 剔除ID PID跟踪RMSE(°)'.split()).to_csv(T/'A04_历史口径.csv',encoding='utf-8-sig',index=False)
env=A/'01_environment'
docs=[Path('PROJECT_PLAN.md'),env/'PROJECT_SUMMARY.before.md.txt',Path('gym-pybullet-drones/README.md'),*[p for p in sorted(Path('docs').rglob('*.md')) if not p.is_symlink()]]
pd.DataFrame([[str(p),len(p.read_text().splitlines()),sha(p),' / '.join(s.strip('# ') for s in p.read_text().splitlines() if s.startswith('## '))] for p in docs],columns=['文件','行数','SHA256','章节']).to_csv(env/'DOCUMENTS.csv',encoding='utf-8-sig',index=False)
from PIL import Image
orig=[]
for p in sorted([*R.rglob('*.png'),*D.parent.rglob('*.png')]):
 with Image.open(p) as im:
  orig.append([str(p),*im.size,sha(p)]);im.verify()
pd.DataFrame(orig,columns=['原图','宽(px)','高(px)','SHA256']).to_csv(env/'ORIGINAL_FIGURES.csv',encoding='utf-8-sig',index=False)
print(len(orig),len(d),len(docs))
from html import escape as esc
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四旋翼姿态控制 · 精选实验图</title>
<style>
body{margin:0;background:#eef3f6;color:#15364a;font:16px/1.75 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:1em}
header,article{background:white;padding:1.5em 3vw;margin:1.2em 0;border-radius:9px}
h1,h2{line-height:1.35}h2{border-left:5px solid #29766d;padding-left:.5em}
a{color:#20587b;text-decoration-thickness:1px;text-underline-offset:4px}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px}
img{width:100%;max-height:77vh;object-fit:contain}p{overflow-wrap:anywhere}
aside{background:#eaf3f0;padding:12px 20px}small{color:#416075;overflow-wrap:anywhere}
@media print{article{break-before:page;break-inside:avoid}img{max-height:55vh}nav{display:none}}
</style><main id="top"><header><h1>四旋翼姿态控制 · 精选实验图</h1>
<p>20 张精选图　/　点击图片查看原尺寸　/　三种子为 20261214 至 20261216，误差棒均为样本标准差。PID 为确定性对照。T 为表号，原项目路径为外部出处。</p><nav>"""
for i,(_,title,*_) in enumerate(sel,1):page+=f'<a href="#p{i}">{i:02d}　{title}</a>'
page+='</nav></header>'
for i,(code,title,axis,who,v,con,lim) in enumerate(sel,1):
 k='F'+code;t,_,s,_=fig[k];p=selected[k]
 page+=f'<article id="p{i}"><h2>{i:02d}　{title} · {k}</h2><a href="{p}"><img loading="lazy" alt="{t}" src="{p}"></a><p>{axis} {who}。</p><aside>{v} {con}</aside><p>解读限制　{lim}</p><p>图注　{t}。{con}</p><small>来源　{esc(s)}</small><p><a href="{p}">PNG 原图</a>　<a href="{p[:-3]}pdf">PDF</a>　<a href="{p[:-3]}svg">SVG</a>　<a href="#top">返回目录</a></p></article>'
for root in [A,U]:write(root/'figures_selected/index.html',page+'</main></html>')
