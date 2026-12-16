from data import *
import openpyxl as xl
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from unicodedata import east_asian_width
tables={}
def add(no,title,d,src,desc):
 tables[no]=(f'{no:02d}_{title}',pd.DataFrame(d),src,desc)
def group(d,by,metrics):
 rec=[]
 for key,q in d.groupby(by,sort=False):
  if len(q)==1:continue
  v=dict(zip(by,key));v['种子']=None
  for op in ['均值','样本标准差']:
   rec.append({**v,'口径':'三种子'+op,**(q[metrics].mean() if op=='均值' else q[metrics].std()).to_dict()})
 d=d.copy();d.insert(len(by)+1,'口径',np.where(d['种子'].isna(),'确定性','单种子'))
 return pd.concat([d,pd.DataFrame(rec)],ignore_index=True)
split=js(D/'index/splits.json')
runs=[]
for r in map(json.loads,(D/'runs.jsonl').read_text().splitlines()):
 i=r['id'];p=D/f'ep_{i:04d}.npz'
 assert sha(p)==r['sha256']
 with np.load(p) as z:
  assert len(z['state'])==r['samples'] and r['axis_clip_steps']==z['axis_clip'].any(1).sum()
  runs.append([kinds[r['kind']],i,r['samples'],r['axis_clip_steps'],z['motor_clip'].any(1).sum(),z['env_clip'].any(1).sum(),*[int(i in split[k]) for k in ['train','val','test']],str(p)])
ds=pd.DataFrame(runs,columns='动作 ID 步数 限幅帧 PWM饱和帧 RPM裁剪帧 训练 验证 测试 原文件'.split())
assert len(ds)==300 and ds.步数.sum()==219600 and ds.限幅帧.sum()==9614 and all(ds[['训练','验证','测试']].sum(axis=1)==1)
drows=[]
for k,q in [*ds.groupby('动作',sort=False),('合计',ds)]:
 drows.append([k,len(q),q.步数.iloc[0] if k!='合计' else None,q.步数.sum(),q.步数.sum()/240,q.限幅帧.sum(),q.限幅帧.sum()/q.步数.sum(),q.PWM饱和帧.sum(),q.RPM裁剪帧.sum(),*[q[v].sum() for v in ['训练','验证','测试']],*[(q[v]*q.步数).sum() for v in ['训练','验证','测试']]])
add(1,'数据集统计',pd.DataFrame(drows,columns='动作 轨迹数 每条步数 总帧 总时长(s) 限幅帧 限幅率(%) PWM饱和帧 RPM裁剪帧 训练条 验证条 测试条 训练帧 验证帧 测试帧'.split()),'datasets/phase2/formal/{runs.jsonl,index/splits.json,ep_*.npz}','任一轴裁剪算一帧。时长为总帧除以240。合计不设单条步数。')
ds.to_csv(T/'A01_轨迹索引.csv',index=False,encoding='utf-8-sig')
structs=[];settings=[];records=[];offs=[]
for x in tr.itertuples():
 h,stride,n=struct(x);l='LSTM' in x.model;t=x.phase=='微调';cap=240 if x.phase=='MLP240' else 600
 f=Path(x.checkpoint);p=Path(x.history);summ=js(p.parent/'summary.json');a=history(p)
 assert sha(f)==summ['checkpoint_sha256'] and np.isclose(a.val.min(),x.best_val) and a.loc[a.val.idxmin(),'cycle']==x.best_cycle and a.cycle.max()==x.cycles and x.cycles*172==x.updates
 m=x.m;seed=x.seed
 structs.append([m,seed,9 if l else h*9,h,stride,(h-1)*stride*1000/240,1 if l else 2,32 if l else 64,'sigmoid / tanh' if l else 'ReLU',3,n,f.stat().st_size,str(f)])
 size={'D25':60,'D50':120}.get(x.model,240)
 settings.append([m,seed,size,size*732,cap,x.passes//x.cycles,172,1024,'Adam','标准化MSE',.0001 if t else .001,.00001,'Plateau ×0.5，耐心40，相对0.001' if t else 'Cosine T='+str(cap),'双百轮平台或75轮背离，见总结' if t else str(35 if cap==240 else 60)+'周期无验证新低','原最佳，重置Adam' if t else '随机初始化',x.stop,str(f.parent/'config.json')])
 source=pred(x)
 with np.load(source) as z:
  e=z['bounded' if 'bounded' in z else 'prediction']-z['u']
  assert e.shape==(21960,3) and set(z['episode_id'])==set(split['test'])
 mse=np.mean(e**2);rm=np.sqrt(mse);ma=np.abs(e).mean();p95=np.quantile(abs(e),.95);peak=abs(e).max()
 offs.append([m,seed,mse,rm,ma,p95,peak,*np.sqrt(np.mean(e**2,axis=0)),str(source)])
 records.append([m,seed,size,cap,x.cycles,x.passes,x.updates,x.best_cycle,a.train.min(),x.best_train,x.best_val,rm,ma,p95,peak,summ.get('loop_seconds',summ.get('seconds')),x.source_cycle,str(p)])
add(2,'模型结构',pd.DataFrame(structs,columns='模型 种子 输入宽度 窗口帧 间隔帧 跨度(ms) 隐层数 宽度 激活 输出维度 参数量 权重字节 权重路径'.split()),'checkpoints/**/config.json、best.pt，attitude_learning/{models,lstm}.py','MLP为展平宽度，LSTM为每帧宽度。跨度=(窗口−1)×间隔/240。H1与重复帧跨度为0。文件含配置。')
add(3,'训练超参数',pd.DataFrame(settings,columns='模型 种子 训练轨迹 训练帧 预算周期 遍每周期 更新每周期 批量 优化器 损失 初始学习率 下限 调度 早停 初始化 停止标签 配置'.split()),'T02权重同目录配置，results/phase6_extra/lock.json','每172次梯度更新后验证。三轴标准化MSE严格下降更新最佳。学习率为无量纲。')
tc='模型 种子 训练轨迹 预算周期 实际周期 总遍数 梯度更新 最佳周期 最小训练MSE 最佳点训练MSE 最佳验证MSE RMSE(ΔPWM) MAE(ΔPWM) P95(ΔPWM) 最大绝对(ΔPWM) 循环耗时(s) 继承原周期 历史文件'.split()
train=pd.DataFrame(records,columns=tc)
off=pd.DataFrame(offs,columns='模型 种子 MSE(ΔPWM²) RMSE(ΔPWM) MAE(ΔPWM) P95(ΔPWM) 最大绝对(ΔPWM) Roll(ΔPWM) Pitch(ΔPWM) Yaw(ΔPWM) 预测文件'.split())
for no,title,sub in [(4,'MLP训练结果',train[:42]),(7,'LSTM训练结果',train[42:])]:
 add(no,title,sub,'T09预测文件、各行history.csv和同目录summary.json','训练和验证为标准化MSE。最佳点按验证选，另列全程训练最小值。继承轮次仅微调有。耗时为单任务。')
add(9,'离线拟合对比',group(off,['模型'],list(off.columns[2:-1])),'逐行预测NPZ，见预测文件列','测试21960帧，限幅后减专家u。各轴列为RMSE，P95与最大值取三轴全部绝对分量。')
assess=assess.drop(columns=['曲线','建议','演示'])
for k in list(assess):
 if k.endswith('_pct'):assess[k]=assess[k]/100;assess=assess.rename(columns={k:k[:-4]+'(%)'})
add(8,'收敛性分析',assess,str(C/'assessment.csv')+'、windows.csv、T04/T07历史文件','末窗历史最佳改善与实际验证CV。窗口不足留空。原严格判据仅首次微调适用，分类沿用复查。')
closed=[];general=[];ab=[];recovery=[];noise_rows=[]
for (m,n),q in ids.groupby(['m','seed'],sort=False):
 assert len(q)==30 and q.complete.all()
 stat=q[q.segments.notna()];valid=stat[stat.settle_s.notna()]
 ov=[]
 for x in stat.itertuples():
  with np.load(x.src) as z:
   y=np.rad2deg(z['state'][:,7:10]);r=np.rad2deg(z['target'])
   for j in np.split(np.arange(len(y)),int(x.segments)):
    a=j[0];diff=r[a]-(r[a-1] if a else y[0])
    ov.extend(np.maximum(0,((y[j]-r[j])*np.sign(diff)).max(0))[abs(diff)>1e-8])
 v=pooled(q)
 closed.append([m,n or None,v,*[pooled(q,'rmse_'+s) for s in ['roll','pitch','yaw']],np.average(q.mae,weights=q.frames),np.average(valid.settle_s,weights=valid.segments),valid.segments.sum(),np.mean(ov),pooled(stat,'steady','segments'),len(q),q.complete.sum(),q.complete.mean(),q.success.sum(),q.success.mean()])
 z=gen[(gen.m==m)&(gen.seed==n)]
 for fam,a in [('全部',z),*z.groupby('family')]:
  sub=a[a.id.isin(common)]
  general.append([m,fam+families.get(fam,''),n or None,len(a),a.success.sum(),a.success.mean(),a.complete.sum(),a.complete.mean(),len(sub),pooled(sub)])
 if m!='PID':
  u=off[(off.模型==m)&(off.种子==n)].iloc[0]
  ab.append([m,n,u.iloc[3],v,q.success.mean(),z.success.mean(),z.complete.mean(),pooled(z[z.id.isin(common)])])
src='results/{phase5_extra,phase6_extra}/stats/cases.csv，A02逐条索引'
cc='模型 种子 RMSE(°) Roll(°) Pitch(°) Yaw(°) MAE(°) 调节(s) 有效调节段 超调(°) 稳态RMSE(°) 计划条 完整条 完整率(%) 达标条 达标率(%)'.split()
cl=pd.DataFrame(closed,columns=cc)
add(10,'常规闭环性能',group(cl,['模型'],cc[2:]),src,'30条，按帧合并。各轴为RMSE。调节按达标轨迹内段加权，超调按变化轴段，稳态为定值段末48帧。')
gc='模型 工况 种子 计划条 通过条 通过率(%) 完整条 完整率(%) 共同完整条 RMSE(°)'.split()
gn=pd.DataFrame(general,columns=gc)
add(11,'泛化实验',group(gn,['模型','工况'],gc[3:]),src,'全部每种子38条，分类按计划子集，均值是每种子平均条数。误差统一共同32条及其子集。')
ac='模型 种子 动作RMSE(ΔPWM) 常规RMSE(°) 常规达标率(%) 泛化达标率(%) 泛化完整率(%) 共同32条RMSE(°)'.split()
ad=pd.DataFrame(ab,columns=ac)
for no,title,keys in [(5,'数据量消融',('D',)),(6,'历史输入消融',('D100','H'))]:
 add(no,title,group(ad[ad.模型.str.startswith(keys)],['模型'],ac[2:]),'T09、T10、T11，按模型和种子连接','后缀是验证周期预算。D100即H1。误差在同一测试分区计算。')
for (m,mode),q in pulse.groupby(['m','mode'],sort=False):
 for n,a in [*q.groupby('seed')]+([('三种子合计',q)] if len(q)==48 else []):
  recovery.append([m,mode,n or None,int(len(a)),a.recovered.sum(),a.recovered.mean(),a.complete.sum(),a.complete.mean(),a.recovery_s.mean(),a.low_z.sum(),a.groupby('seed').recovered.mean().std() if len(a)>16 else None])
add(12,'强扰动恢复',pd.DataFrame(recovery,columns='模型 协议 种子 计划次 恢复次 恢复率(%) 完整次 完整率(%) 成功平均耗时(s) 低高度次 种子恢复率SD(%)'.split()),src,'2方向×8等级。放宽2秒是5秒截面。仅合计行列种子间样本标准差。')
for (m,mode,l,n),q in noise.groupby(['m','setting','level','seed']):
 l=int(l)
 us=[np.load(f)['u'] for f in q.src]
 noise_rows.append([m,mode,l,n or None,[0,.02,.1,.3][l] if mode in ('N1','N3') else 0,[0,.01,.05,.15][l] if mode in ('N2','N3') else 0,np.sqrt(np.mean([np.var(u,axis=0) for u in us])),np.sqrt(np.mean(q.delta_u**2)),q.clip_pct.mean()/100,pooled(q),q.success.mean()])
nc='模型 通道 等级 种子 角噪声SD(°) 角速率噪声SD(rad/s) 动作时间标准差RMS(ΔPWM) 动作波动·相邻差RMS(ΔPWM) 轴限幅率(%) 跟踪RMSE(°) 达标率(%)'.split()
add(13,'噪声及控制输出',group(pd.DataFrame(noise_rows,columns=nc),nc[:3],nc[4:]),src,'N0无，N1角，N2角速度，N3联合。每格双方向。波动取每条各轴时间总体方差平均后开方，含指令变化。')
costs=cost();costs['budget']=1e6/240
costs.loc[costs.seed==0,'seed']=np.nan
costcols='模型 种子 参数量 推理次数 推理均值(μs) 推理P95(μs) 推理P99(μs) 推理超期次 控制次数 控制均值(μs) 控制P95(μs) 控制P99(μs) 控制超期次 周期预算(μs)'.split()
cs=costs['m seed parameters infer_n infer_mean_us infer_p95_us infer_p99_us infer_over_period control_n control_mean_us control_p95_us control_p99_us control_over_period budget'.split()].copy();cs.columns=costcols
add(14,'计算成本',group(cs,['模型'],costcols[2:]),'results/phase6/stats/serial.csv（PID和MLP）、phase6_extra/stats/serial.csv（LSTM）','串行基准。PID无网络参数和推理。分位数分种子后汇总，控制不含物理步进和渲染。')
failure=[]
for i,xs in failsets():
 for x in xs:
  with np.load(x.src) as z:
   ini=np.rad2deg(z['state'][0,7:10]);end=np.rad2deg(z['next_state'][-1,7:10])
  fail='高度低于0.2m' if x.low_z else f'{["Roll","Pitch","Yaw"][np.argmax(abs(end))]}越界' if not x.complete else '跟踪未达标' if not x.success else '达标'
  note={168:'正弦滞后',194:'MLP首帧Pitch反号，仍达标',5007:'微调提前15步越界',5026:'微调提前15步越界',5022:'原训成功，微调提前越界',5023:'原训成功，微调提前越界',5011:'回正后掉高，放宽5s，1.9 mN·m',5019:'N3高噪声，PID剧烈波动'}[i]
  failure.append([i,x.code,x.m,x.seed or None,*ini,x.horizon,x.actual_s,x.actual_s if not x.complete else None,fail,x.reason,x.z_end_m,x.clip_pct/100,x.delta_u,note,f'F11-{i}',f'11_failure_cases/figures/F11-{i}.png',x.src])
add(15,'典型失败案例',pd.DataFrame(failure,columns='工况 代码 模型 种子 初始Roll(°) 初始Pitch(°) 初始Yaw(°) 计划(s) 实际(s) 提前终止(s) 表现 停止或失分原因 末高(m) 限幅率(%) 动作差RMS(ΔPWM) 案例对比 图号 完整归档相对路径 原始文件'.split()),src,'均从2m静止起步，终止看步后真值。达标对照无停止原因。代码区分固定与诊断工况。')
key=[]
for m in main+['基础MLP #211','LSTM-25原训 #16','LSTM-25微调 #16']:
 model=base if m.startswith('基础') else m.split()[0];n=ss if m.startswith('基础') else ss+2 if ' #' in m else None
 def subset(d):
  q=d[d.模型==model];return q if not n else q[q.种子==n]
 a=subset(off);q=subset(cl);gq=subset(gn.query("工况=='全部'"));z=pulse[(pulse.m==model)&(pulse['mode']=='放宽5s')]
 if n:z=z[z.seed==n]
 key.append([m,n or ('确定性' if model=='PID' else '三种子均值'),a.iloc[:,3].mean(),a.iloc[:,3].std(),q.iloc[:,2].mean(),q.iloc[:,2].std(),q.达标条.mean(),q.完整条.mean(),gq.通过条.mean(),gq.完整条.mean(),gq.iloc[:,5].mean(),gq.iloc[:,9].mean(),gq.iloc[:,9].std(),z.recovered.sum(),len(z),z.recovered.mean(),subset(cs).iloc[:,9].mean()])
add(16,'最终核心结果',pd.DataFrame(key,columns='模型 种子或口径 离线RMSE(ΔPWM) 离线SD(ΔPWM) 常规RMSE(°) 常规SD(°) 常规达标/30 常规完整/30 泛化通过/38 泛化完整/38 泛化通过率(%) 共同32RMSE(°) 共同32SD(°) 放宽5s恢复总数 试验总数 恢复率(%) 控制均值(μs)'.split()),'T09–T14，#16代表种子20261216，#211代表基础最佳周期','三种子行计数为平均每种子，唯恢复按总次数。SD为样本标准差，仅多种子有。PID无离线模仿误差。')
live=read(S/'live.csv').query("suite=='all'").copy()
live['m']=[name(x.group,x.stage) for x in live.itertuples()]
lt=live[['m','seed','field','n','mean_us','p95_us','p99_us','max_us','over_period']].copy()
lt.columns='模型 种子 环节 计时次数 均值(μs) P95(μs) P99(μs) 最大(μs) 超周期次'.split()
add(18,'仿真在线计时',lt,str(S/'live.csv'),'全部套件，infer为推理，control为控制计算。并发负载下计时，区别于T14。')
dt=cases[['m','seed','code','suite','family','setting','level','horizon','actual_s','frames','success','complete','rmse','clip_pct','delta_u','recovered','recovery_s','low_z','reason','src']].copy()
dt.loc[dt.seed==0,'seed']=np.nan;dt['clip_pct']=dt.clip_pct/100
dt.columns='模型 种子 工况 套件 类别 设置 等级 计划(s) 实际(s) 帧数 达标 完整 实跑RMSE(°) 限幅率(%) 动作差RMS(ΔPWM) 恢复 恢复时间(s) 低高度 原因 外部NPZ'.split()
dt.to_csv(T/'A02_工况索引.csv',index=False,encoding='utf-8-sig')
add(17,'数据来源',[], 'experiment_archive/scripts/{data,tables}.py','原始路径均相对项目根，组员包内作为外部出处。')
tables[17]=(tables[17][0],pd.DataFrame([[n,src,'experiment_archive/scripts/tables.py',desc] for _,(n,d,src,desc) in sorted(tables.items())],columns=['表号及名称','外部来源','汇总脚本','定义和空白说明']),*tables[17][2:])
wb=xl.Workbook();wb.remove(wb.active)
for i,(name_,df,_,_) in sorted(tables.items()):
 df.to_csv(T/(name_+'.csv'),index=False,encoding='utf-8-sig')
 ws=wb.create_sheet(name_);ws.append(list(df.columns));ws.freeze_panes='A2';ws.sheet_view.showGridLines=False
 ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
 color=['174962','226A68','444F75'][(i-1)//6];ws.sheet_properties.tabColor=color
 for row in df.itertuples(index=False,name=None):
  ws.append([None if pd.isna(v) else v for v in row])
 ws.auto_filter.ref=ws.dimensions
 for j,col in enumerate(ws.columns,1):
  k=col[0].value
  width=max(14,min(54,max(sum(2 if east_asian_width(z) in 'WF' else 1 for z in str(c.value)) for c in col if isinstance(c.value,str))+5))
  ws.column_dimensions[get_column_letter(j)].width=width
  for c in col:
   head=c.row==1
   c.font=Font(name='Microsoft YaHei',size=10,bold=head,color='FFFFFF' if head else '16374B')
   c.fill=PatternFill('solid',fgColor=color if head else ('EAF3F7' if c.row%2==0 else 'FFFFFF'))
   c.alignment=Alignment(vertical='center',horizontal='center' if head else None,wrap_text=isinstance(c.value,str))
   if c.data_type=='n':
    c.number_format='0.000%' if '(%)' in k else '0.00000000' if '学习率' in k or k=='下限' or 'MSE' in k and '(' not in k or k in ['最佳验证','末轮验证'] else '0.00000' if '(°)' in k else '0.000' if '(' in k or '/' in k else '0.0000' if isinstance(c.value,float) and not c.value.is_integer() else '0'
 for j in range(1,ws.max_row+1):ws.row_dimensions[j].height=30 if j==1 else 65 if i in (8,17) else 42 if i in (2,3,4,7,9,15) else 24
wb.save(T/'EXPERIMENT_RESULTS.xlsx')
print(tables[16][1].round(6).to_string(index=False))
print(ad.groupby('模型').mean().iloc[:,1:3])
