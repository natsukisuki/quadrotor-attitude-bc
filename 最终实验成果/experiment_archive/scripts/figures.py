"""统一图谱。全部使用原始采样或明确标注的统计量。"""
from data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import sys
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.edgecolor':'#8696a4','axes.labelcolor':'#253e50','text.color':'#19374b','axes.grid':True,'grid.color':'#dde4e8','grid.linewidth':.6,'lines.linewidth':1.5,'pdf.fonttype':42,'svg.fonttype':'path','path.simplify':False,'axes.unicode_minus':True})
colors=['#265e89','#b15835','#228371','#815895','#997321','#486575']
styles=['-','--','-.',':'];axes=['Roll','Pitch','Yaw']
def make(rows=1,cols=1,w=9,h=None):
 return plt.subplots(rows,cols,figsize=(w,h or (4.9 if rows==1 else rows*2.12+1.6)),squeeze=False)
def save(k,title,src,note='',legend=False):
 f=plt.gcf();loc=next(A.glob(k[:2]+'_*'))/'figures';loc.mkdir(exist_ok=True)
 f.suptitle(title,y=1-.13/f.get_figheight(),size=16,weight='bold')
 if legend:
  kv={l:h for a in f.axes for h,l in zip(*a.get_legend_handles_labels())}
  f.legend(kv.values(),kv.keys(),loc='upper center',bbox_to_anchor=(.5,1-.48/f.get_figheight()),frameon=False,ncol=len(kv),fontsize=10,columnspacing=1.5)
 if note:f.text(.5,.11/f.get_figheight(),note,ha='center',fontsize=9,color='#456174')
 f.tight_layout(rect=(0,.34/f.get_figheight() if note else 0,1,1-(.88 if legend else .5)/f.get_figheight()),pad=.85)
 for ext in ['png','pdf','svg']:
  f.savefig(loc/f'F{k}.{ext}',dpi=310,facecolor='white')
 plt.close(f)
 print(f'F{k}|{title}|{loc.relative_to(A)}/F{k}.png|{src}|{note}',flush=True)
def plot(a,t,y,i,label,**kw):
 a.plot(t,y,styles[i%4],color=colors[i],label=label,**kw)
def grid(a):a.grid(axis='x',visible=False)
def xt(a):a.set_xlabel('时间 (s)')
def series(x,k):return np.rad2deg(x['state'][:,7:10] if k=='state' else x[k])
def tab(i):return read(next(T.glob(f'{i:02d}_*.csv')))
if 'early' in sys.argv:
 d=tab(1).iloc[:5]
 f,aa=make(1,2,w=9.8)
 for a,k,u in zip(aa[0],['轨迹数','总帧'],['轨迹数 (条)','样本量 (帧)']):
  grid(a);b=a.bar(d.动作,d[k],color=colors[:5],width=.67);a.set_ylabel(u);a.bar_label(b,padding=3);a.set_ylim(0,d[k].max()*1.16);a.tick_params(axis='x',labelsize=9)
 save('02-01','五类指令的轨迹数与样本量','T01','每类 60 条，指令时长决定了各类的样本权重')
 f,aa=make(5,1,h=9.8)
 for i,(k,j) in enumerate(zip(kinds.values(),examples)):
  v=np.load(D/f'ep_{j:04d}.npz');a=aa[i,0]
  for t in range(3):plot(a,v['time_s'],series(v,'state')[:,t],t,axes[t])
  a.set_ylabel(f'{k} #{j}\n姿态 (°)');a.margins(x=0)
 xt(a);save('02-02','PID 专家在五类指令下的姿态响应','datasets/phase2/formal/ep_{0015,0046,0007,0203,0194}.npz','各行保留原始时长和独立纵轴，均为施加动作前的姿态',True)
 f,aa=make(h=3.6);a=aa[0,0];left=0
 for i,(k,v) in enumerate(zip(['训练','验证','测试'],[240,30,30])):
  a.barh([0],v,left=left,color=colors[i]);a.text(left+v/2,0,f'{k}\n{v} 条\n{v/3:.0f}%',ha='center',va='center',color='white');left+=v
 a.set_yticks([]);a.set_xlim(0,300);a.set_xlabel('累计轨迹数 (条)');save('02-03','按完整轨迹分层划分','T01，A01','各动作按 48 / 6 / 6 划分，帧数分别为 175680、21960、21960')
 arr=[]
 for p in sorted(D.glob('ep_*.npz')):
  with np.load(p) as z:arr.append(np.c_[series(z,'state'),z['state'][:,13:16],z['u']])
 arr=np.concatenate(arr)
 for j,(k,u) in enumerate(zip(['姿态角','世界角速度','专家控制增量'],['°','rad/s','ΔPWM'])):
  f,aa=make(1,3,w=10.5,h=4.1)
  for t,a in enumerate(aa[0]):
   a.hist(arr[:,j*3+t],bins=65,log=True,color=colors[t]);a.set_xlabel((axes[t] if j!=1 else 'xyz'[t])+' ('+u+')')
  aa[0,0].set_ylabel('频数 (帧，对数轴)');save(f'02-0{4+j}',k+'的全量分布','A01 全部正式NPZ','219600 帧，单轴 65 个等宽区间')
 f,aa=make();a=aa[0,0];b=a.bar(d.动作,100*d['限幅率(%)'],color=colors[:5]);a.bar_label(b,fmt='%.2f%%',padding=3);a.set_ylabel('任一轴限幅率 (%)');a.set_ylim(0,12);grid(a)
 save('02-07','轴限幅与电机饱和检查','T01','任一轴限幅 9614 帧，电机 PWM 饱和和环境 RPM 裁剪均为 0 帧')
 p='results/phase3/train/history.csv';v=history(p)
 for j,q in enumerate([v,v.tail(50)]):
  f,aa=make(2,1,h=6.2);a,b=aa[:,0]
  for i,k in enumerate(['train','val']):
   ax=b if j and i else a;plot(ax,q.cycle,q[k],i,['训练','验证'][i]);ax.set_ylabel('标准化 MSE (无量纲)')
  if not j:a.set_yscale('log');plot(b,v.cycle,v.lr,2,'学习率');b.set_ylabel('学习率 (无量纲)');b.ticklabel_format(style='sci',scilimits=(0,0),axis='y')
  for ax in (a,b):ax.axvline(211,color='#3d4d59',ls=':',label='最佳周期 211')
  b.set_xlabel('验证周期 (次)');save('03-0'+str(j+1),['基础 MLP 的训练损失与学习率','基础 MLP 最后 50 个验证周期'][j],p,'种子 20261214，最佳验证 MSE 0.056031，末值 0.056062'+('，上图为对数轴' if not j else '，两图纵轴独立'),True)
 p='results/phase3/test/predictions.npz';z=np.load(p);ix=z['episode_id']==194;e=z['bounded']-z['u']
 for j in range(2):
  f,aa=make(3)
  for i,a in enumerate(aa[:,0]):
   for t,v in enumerate([z['u'],z['bounded']] if not j else [e]):plot(a,z['time_s'][ix],v[ix,i],t,['PID 标签','MLP 预测'][t] if not j else '预测减标签')
   a.set_ylabel(axes[i]+' (ΔPWM)')
  xt(a);save('03-0'+str(j+3),['随机组合 #194 的专家动作与离线预测','随机组合 #194 的三轴预测误差'][j],p,'基础 MLP 第 211 周期，输入来自同一条专家轨迹，首帧 Pitch 误差约 2997 ΔPWM',True)
 for j in range(2):
  f,aa=make(1,3,w=10.7,h=4.4)
  for i,a in enumerate(aa[0]):
   if j:a.hist(e[:,i],bins=80,log=True,color=colors[i]);a.set_xlabel('误差 (ΔPWM)')
   else:a.scatter(z['u'][:,i],z['bounded'][:,i],s=1,alpha=.18,color=colors[i],edgecolors='none');a.plot([-3200,3200],[-3200,3200],'k--',lw=1);a.set_xlabel('专家 (ΔPWM)');a.set_aspect('equal')
   a.set_title(axes[i])
  aa[0,0].set_ylabel('频数 (帧，对数轴)' if j else '预测 (ΔPWM)');save('03-0'+str(j+5),['测试集的预测与专家标签','测试集三轴误差分布'][j],p,'基础 MLP，全部 21960 个测试帧'+('，预测减专家' if j else '，虚线为完全一致'))
 for j,i in enumerate(examples+[203]):
  files=[f'results/phase4/formal/{k}_{i}.npz' for k in ['pid','mlp']]
  if j==5:files.append(f'results/phase6_extra/runs/LSTM-10_20261214/fixed_{i}_0.npz')
  f,aa=make(3)
  for k,p in enumerate(files):
   z=np.load(p)
   for t,a in enumerate(aa[:,0]):
    if not k:a.plot(z['time_s'],series(z,'target')[:,t],color='#424954',ls=':',lw=2,label='目标')
    plot(a,z['time_s'],series(z,'state')[:,t],k,['PID','基础 MLP','LSTM-10 微调'][k],lw=[2.4,1.6,1.2][k]);a.set_ylabel(axes[t]+' (°)');a.margins(x=.005)
  xt(a);save(f'04-0{j+1}',(list(kinds.values())+['三种控制器的正弦响应'])[j]+f'   ·   工况 {i}','，'.join(files),'独立闭环，神经网络种子 20261214。曲线接近时可查 T10 的汇总误差',True)
if 'failure' in sys.argv:
 for i,xs in failsets():
  f,aa=make(3,2,w=11.4,h=7.7)
  for j,x in enumerate(xs):
   z=np.load(x.src);t=z['time_s'];post=t+1/240
   for d,(a,b) in enumerate(aa):
    if not j:a.plot(t,series(z,'target')[:,d],color='#444c55',ls=':',lw=1.8,label='参考')
    val=series(z,'next_state')[:,7+d];plot(a,post,val,j,x.m,lw=1.6);a.set_ylabel(axes[d]+' (°)')
    if not x.complete:a.plot(post[-1],val[-1],'x',ms=8,color=colors[j],mew=2)
    plot(b,t,z['u'][:,d],j,x.m,lw=.8 if i==5019 else 1.25);b.set_ylabel(axes[d]+' (ΔPWM)')
  for a in aa[-1]:xt(a)
  aa[0,0].set_title('步后姿态');aa[0,1].set_title('混控前控制增量')
  title={168:'正弦跟踪超出误差门槛',194:'首次动作反号后仍达标',5007:'大阶跃下提前越界',5026:'反向大阶跃下提前越界',5022:'微调后新增 Pitch 越界',5023:'大初偏下新增 Pitch 越界',5011:'强脉冲后回正与掉高',5019:'强联合噪声下的动作波动'}[i]
  save(f'11-{i}',f'{title}   ·   {i}','，'.join(x.src for x in xs),f'网络种子 {xs[-1].seed}，'+('叉号标出提前停止，未补齐后续轨迹' if any(not x.complete for x in xs) else '各自闭环，动作限幅为 ±3200 ΔPWM'),True)
  if i==5011:
   f,aa=make(2)
   for j,x in enumerate(xs):
    z=np.load(x.src);t=z['time_s']+1/240
    for a,v,u in zip(aa[:,0],[abs(series(z,'next_state')[:,7:10]).max(1),z['next_state'][:,2]],['最大轴偏差 (°)','高度 (m)']):
     plot(a,t,v,j,x.m);a.set_ylabel(u)
     if not x.complete:a.plot(t[-1],v[-1],'x',ms=8,color=colors[j],mew=2)
   a.axhline(.2,ls=':',color='k');xt(a);save('09-05','姿态回正后仍可能持续掉高','T15，relaxed_5011_1.9','+X 脉冲 1.9 mN·m，放宽 5 s，种子 20261215，虚线为高度下限，叉号为终止点',True)
sd='神经网络为三种子均值，误差棒为样本标准差。PID 为确定性对照'
def values(no,col,models):
 d=tab(no);d=d[d.口径.isin(['确定性','单种子'])]
 return [d[d.模型==m][col].values for m in models]
def dots(a,labels,sets,unit,zero=True):
 for j,(name_,data) in enumerate(sets):
  pos=np.arange(len(labels))+(j-(len(sets)-1)/2)*.17
  y=np.array([np.mean(v) for v in data]);err=np.array([np.std(v,ddof=1) if len(v)>1 else 0 for v in data])
  a.errorbar(pos,y,yerr=err,fmt='os^D'[j],label=name_,capsize=4,color=colors[j],ms=7,lw=1.5)
 a.set_xticks(range(len(labels)),labels);a.set_xlim(-.5,len(labels)-.5);a.set_ylabel(unit);grid(a)
 if zero:a.set_ylim(bottom=0)
def heat(a,v,x,y,lim,fmt):
 a.grid(False);a.imshow(v,aspect='auto',cmap='Blues',vmin=0,vmax=lim)
 a.set_xticks(np.arange(len(x)),x);a.set_yticks(np.arange(len(y)),y)
 for (i,j),n in np.ndenumerate(v):a.text(j,i,format(n,fmt),ha='center',va='center',color='white' if n>lim*.56 else '#193b54')
def errline(a,x,y,j,n,marker=True):
 a.errorbar(x,[np.mean(v) for v in y],yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in y],color=colors[j],ls=styles[j],capsize=3,marker='os^D'[j] if marker else '',ms=5,label=n)
if 'analysis' in sys.argv:
 for j,labels in enumerate([['D25','D50','D100'],['D100','H5-S1','H5-S5','H5-S10','H5-Repeat']]):
  f,aa=make(2,h=6.8)
  for t,(a,col) in enumerate(zip(aa[:,0],['动作RMSE(ΔPWM)','常规RMSE(°)'])):
   dots(a,labels,[(str(b)+' 周期预算',values(5+j,col,[m+'-'+str(b) for m in labels])) for b in [240,600]],col,not t)
  save(f'05-0{j+1}',['训练轨迹数量对离线与闭环误差的影响','历史间隔与重复当前帧对照'][j],f'T0{j+5}','三种子均值 ± 样本标准差。下图为局部刻度点图，两个面板单位不同',True)
 f,aa=make(2,w=10,h=6.5);labs=['D25','D50','D100','H5-S1','H5-S5','H5-S10','H5-Repeat']
 for t,b in enumerate(['240','600']):
  a=aa[t,0];v=np.array(values(9,'RMSE(ΔPWM)',[m+'-'+b for m in labs]))
  for j in range(3):a.scatter(np.arange(7)+(j-1)*.12,v[:,j],label=str(ss+j),color=colors[j],marker='os^'[j])
  a.set_xticks(range(7),labs);a.set_ylabel(b+' 周期预算\nRMSE (ΔPWM)');grid(a)
 save('05-03','各配置在不同训练种子下的离线误差','T09','每点代表一次独立训练，固定测试集',True)
 for j,h in enumerate([5,10,25]):
  f,aa=make(2,2,w=10.4,h=6.8)
  for t,phase in enumerate(['原训','微调']):
   for x in tr[tr.m==f'LSTM-{h}'+phase].itertuples():
    q=history(x.history)
    for l,key in enumerate(['train','val']):
     a=aa[l,t];plot(a,q.cycle,q[key],x.seed-ss,str(x.seed),lw=1.15);a.set_ylabel(('训练' if not l else '验证')+' MSE (无量纲)')
     if not t:a.set_yscale('log')
     if not l:a.set_title(phase+('（对数轴）' if not t else '（线性轴）'))
     else:a.set_xlabel('验证周期 (次)')
  save(f'07-0{j+1}',f'LSTM-{h} 的原始训练与首次微调','T07 各行历史文件','各列周期独立，微调从原最佳点开始。原始曲线保留全部波动',True)
 f,aa=make(2,h=6.4)
 for a,(no,col) in zip(aa[:,0],[(9,'RMSE(ΔPWM)'),(10,'RMSE(°)')]):
  dots(a,['5 帧','10 帧','25 帧'],[(z,values(no,col,[m+z for m in ['LSTM-5','LSTM-10','LSTM-25']])) for z in ['原训','微调']],col,no==9)
 save('07-04','LSTM 窗口长度与微调前后表现','T09、T10','三种子均值 ± 样本标准差。下图为常规闭环局部刻度点图',True)
 f,aa=make(1,2,w=9,h=4.4)
 for a,(no,col) in zip(aa[0],[(9,'RMSE(ΔPWM)'),(10,'RMSE(°)')]):
  dots(a,['H5-S1-600','LSTM-5 原训'],[('均值',values(no,col,['H5-S1-600','LSTM-5原训']))],col,no==9)
 save('07-05','相同五帧历史与 600 周期预算下的结构对照','T09、T10','三种子均值 ± 样本标准差，右图为常规闭环局部刻度点图')
 f,aa=make(2,2,w=10.4,h=6.5)
 for t,z in enumerate(['原训','微调']):
  x=tr[(tr.m=='LSTM-10'+z)&(tr.seed==ss)].iloc[0];d=history(x.history)
  for j,k in enumerate(['val','lr']):
   a=aa[j,t];plot(a,d.cycle,d[k],j,['验证 MSE','学习率'][j]);a.set_ylabel(['验证 MSE (无量纲)','学习率 (无量纲)'][j])
   if not j:
    if not t:a.set_yscale('log')
    a.set_title(z+'最佳周期 '+str(x.best_cycle));a.scatter([x.best_cycle],[x.best_val],color=colors[1],s=36,zorder=5)
   else:a.set_xlabel('验证周期 (次)');a.ticklabel_format(style='sci',axis='y',scilimits=(0,0))
 save('08-01','LSTM-10 通过原严格判据的训练实例','T07、T08，LSTM-10 / 20261214','种子 20261214。左上对数轴，圆点为验证最低值。微调在最低学习率运行 187 周期')
 f,aa=make(1,2,w=10.5)
 for j,z in enumerate(['原训','微调']):
  a=aa[0,j]
  for i,h in enumerate([5,10,25]):
   curves=[history(x.history).set_index('cycle').val for x in tr[tr.m==f'LSTM-{h}'+z].itertuples()]
   q=pd.concat(curves,axis=1).dropna();plot(a,q.index,q.mean(axis=1),i,'LSTM-'+str(h),lw=1.1)
  a.set_xlabel('验证周期 (次)');a.set_ylabel('验证 MSE (无量纲)');a.set_title(z)
  if not j:a.set_yscale('log')
 save('08-02','三种历史窗口的验证误差','T07 各历史文件','逐周期三种子均值，仅取各组共同记录区间，左图为对数轴。个体曲线见 F07-01 至 03',True)
 d=read(C/'sensitivity.csv').query("phase=='微调'").groupby(['windows','width','threshold_pct']).passed.sum().unstack()
 f,aa=make();heat(aa[0,0],d.values,[str(v)+'%' for v in d.columns],[f'{n} × {w} 周期' for n,w in d.index],9,'.0f')
 aa[0,0].set_xlabel('历史最佳改善率阈值 (%)');save('08-03','平台判据敏感性   ·   满足改善率条件的模型数','results/convergence_review/statistics/sensitivity.csv','每格分母为 9，仅作敏感性分析，未叠加最低学习率条件')
 f,aa=make();d=pd.crosstab(assess.阶段,assess.分类).reindex(['MLP240','MLP600','原训','微调']);heat(aa[0,0],d.values,['A 平台','B 趋稳','C 下降','D 背离或波动'],['MLP 240','MLP 600','LSTM 原训','LSTM 微调'],16,'d')
 save('08-04','60 份正式记录的工程分类   ·   数量（份）','T08','工程分类与原严格判据分开使用。仅微调 LSTM-10 种子 20261214 通过原严格判据')
if 'robust' in sys.argv:
 d=gen.groupby(['m','family']).success.mean().unstack().loc[main]*100
 f,aa=make(w=10,h=6.6);heat(aa[0,0],d.values,list(families.values()),main,100,'.1f')
 save('06-01','七类泛化工况达标率（%）','T11','每种子每类 6 条，长保持 2 条。PID 单次，神经网络三种子合并')
 f,aa=make(w=10,h=5.4);a=aa[0,0];y=np.arange(len(main));grid(a)
 for j,col in enumerate(['success','complete']):
  q=gen.groupby(['m','seed'])[col].mean().groupby(level=0).agg(['mean','std']).loc[main]
  a.barh(y+(j-.5)*.36,100*q['mean'],height=.34,xerr=100*q['std'].fillna(0),label=['性能达标','完整运行'][j],color=colors[j],capsize=3,hatch=['','//'][j])
 a.set_yticks(y,main);a.invert_yaxis();a.set_xlim(0,101);a.set_xlabel('计划工况占比 (%)')
 save('06-02','固定泛化集的达标率与完整率','T11','每个种子分母 38，'+sd,True)
 models=['PID','D100-600','LSTM-10微调','LSTM-25微调']
 for j,suite in enumerate(['step','sine']):
  f,aa=make();a=aa[0,0]
  for i,m in enumerate(models):
   z=cases[(cases.m==m)&(cases.suite==suite)]
   q=z.groupby([z.setting.astype(float),'seed'])[['rmse','success']].agg({'rmse':lambda x:np.sqrt(np.mean(x**2)),'success':'mean'})
   v=q['rmse' if j else 'success'].unstack()*(1 if j else 100)
   errline(a,v.index,v.values,i,m)
  if j:a.axhline(5,ls=':',color='k')
  else:a.set_ylim(-4,106)
  a.set_xlabel(['每段持续时间 (s)','正弦频率 (Hz)'][j]);a.set_ylabel(['达标率 (%)','跟踪 RMSE (°)'][j]);a.set_xticks(v.index)
  save(f'06-0{3+j}',['大阶跃持续时间与达标率','正弦频率与跟踪误差'][j],'A02，套件 '+suite,('每种子每档 6 条。' if not j else '每档双相位，水平线为 5° 门槛。')+sd,True)
 f,aa=make(w=10,h=6);a=aa[0,0];y=np.arange(len(main))
 for i,k in enumerate(['严格2s','放宽2s','放宽5s']):
  z=pulse[pulse['mode']==k].groupby(['m','seed']).recovered.mean().groupby(level=0).agg(['mean','std']).loc[main]
  a.barh(y+(i-1)*.26,z['mean']*100,height=.25,label=k,color=colors[i],hatch=['','//','..'][i],xerr=z['std'].fillna(0)*100,capsize=2)
 a.set_yticks(y,main);a.invert_yaxis();a.set_xlim(0,109);a.set_xlabel('恢复率 (%)')
 save('09-01','终止条件与观察时长对强脉冲恢复率的影响','T12','PID 每协议 16 次，网络每组 48 次，误差棒为种子间样本标准差。放宽 2 s 是 5 s 截面',True)
 f,aa=make();a=aa[0,0]
 for i,m in enumerate(models):
  z=pulse[(pulse.m==m)&(pulse['mode']=='放宽5s')];q=z.groupby([z.setting.astype(float),'seed']).recovered.mean().unstack()
  errline(a,q.index,q.values*100,i,m)
 a.set_xticks(q.index);a.set_xlabel('外力矩幅值 (mN·m)');a.set_ylabel('放宽 5 s 恢复率 (%)');a.set_ylim(-6,136)
 save('09-02','分强度的双方向恢复结果','T12，A02 relaxed 5s','每种子每档 2 个方向，误差棒为种子样本标准差，可超出比例边界',True)
 f,aa=make(2,h=6.5)
 for j,a in enumerate(aa[:,0]):
  for i,m in enumerate(models):
   q=noise[(noise.m==m)&noise.setting.isin(['N0','N3'])].groupby(['level','seed'])['clip_pct' if j else 'delta_u'].agg(lambda v:v.mean() if j else np.sqrt(np.mean(v**2))).unstack()
   errline(a,q.index,q.values,i,m)
  a.set_xticks(range(4),['无噪声','低','中','高']);a.set_ylabel(['动作差 RMS (ΔPWM)','轴限幅率 (%)'][j])
 a.set_xlabel('联合观测噪声等级');save('09-03','观测噪声对动作变化和轴限幅的影响','T13，N0 与 N3','每级双方向。'+sd,True)
 f,aa=make();a=aa[0,0]
 for j,m in enumerate(models):
  x=cases[(cases.m==m)&(cases.code=='relaxed_5011_1.9')&(cases.horizon==5)&cases.seed.isin([0,ss])].iloc[0]
  z=np.load(x.src);plot(a,z['time_s']+1/240,abs(series(z,'next_state')[:,7:10]).max(1),j,m)
 a.axvspan(.5,136/240,color='#777777',alpha=.18);a.set_ylabel('最大轴偏差 (°)');xt(a)
 save('09-04','外力矩撤除后的姿态恢复过程','A02 relaxed_5011_1.9，5s','灰带为 +X 方向 1.9 mN·m 脉冲，网络种子 20261214，放宽条件',True)
if 'compare' in sys.argv:
 def panel(a,labs,rows,title,zero=True,fmt='.2f'):
  a.set_yticks(range(len(labs)),labs);a.invert_yaxis()
  for j,(m,v) in enumerate(zip(labs,rows)):
   if not len(v) or not np.isfinite(v).all():continue
   mu=np.mean(v);s=np.std(v,ddof=1) if len(v)>1 else 0;t=0 if m=='PID' else 1 if not m.startswith('LSTM') else 2 if '微调' in m else 3
   a.errorbar(mu,j,xerr=s,fmt='os^D'[t],color=colors[t],capsize=3,ms=6)
   if fmt:a.annotate(format(mu,fmt),(mu+s,j),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
  a.margins(x=.19,y=.09);a.set_xlabel(title)
  if zero:a.set_xlim(left=0)
  if fmt:
   lo,hi=a.get_xlim();a.set_xlim(lo,hi+(hi-lo)*.18)
 for j,(no,col,label) in enumerate([(9,'RMSE(ΔPWM)','测试动作 RMSE (ΔPWM)'),(10,'RMSE(°)','常规姿态 RMSE (°)')]):
  models=main[1:] if not j else main
  f,aa=make(w=9.4,h=5.7)
  panel(aa[0,0],models,values(no,col,models),label,not j,'.5f' if j else '.2f')
  save('10-0'+str(j+1),['学习控制器的离线拟合误差','PID 与学习控制器的常规跟踪误差'][j],f'T{no:02d}',sd+('。局部刻度点图' if j else ''))
 f,aa=make(1,2,w=10.6,h=4.6)
 for j,(no,col) in enumerate([(9,'RMSE(ΔPWM)'),(10,'RMSE(°)')]):
  a=aa[0,j];ms=['LSTM-'+str(n) for n in [5,10,25]]
  vals=np.array(values(no,col,[m+'原训' for m in ms]))-np.array(values(no,col,[m+'微调' for m in ms]))
  dots(a,ms,[('降幅',vals)],['离线误差降幅 (ΔPWM)','闭环误差降幅 (°)'][j],False)
  a.axhline(0,color='#566676',lw=1)
  for k,v in enumerate(vals):a.annotate(format(v.mean(),'.6f' if j else '.2f'),(k,v.mean()),xytext=(8,2),textcoords='offset points',fontsize=9)
  a.set_xlim(-.42,2.8)
 save('10-03','同一种子微调前后，离线与闭环的误差各降低多少','T09、T10','原训减微调，正值表示改善。三对种子均值 ± 样本标准差，两面板单位不同')
 f,aa=make(1,3,w=10.7,h=4.8)
 for j,(a,y,k) in enumerate(zip(aa[0],[[43.357494,38.404762],[26,24],[13,12]],['动作 RMSE (ΔPWM)','泛化达标 (条 / 38)','放宽 5 s 恢复 (次 / 16)'])):
  z=tab(16).tail(2);v=z[['离线RMSE(ΔPWM)','泛化通过/38','放宽5s恢复总数'][j]].values
  b=a.bar(['原训','微调'],v,color=[colors[3],colors[2]],width=.55);a.bar_label(b,fmt='%.2f' if not j else '%.0f',padding=4)
  a.set_ylim(0,[50,38,16][j]);a.set_ylabel(k);grid(a)
 save('10-04','反例   ·   更低的离线误差伴随更少的成功工况','T16，LSTM-25 / 20261216','同一模型、同一种子 20261216，微调后 5022 和 5023 新增提前越界')
 f,aa=make(1,2,w=11.5,h=5.8)
 for j,(a,col) in enumerate(zip(aa[0],['推理均值(μs)','控制均值(μs)'])):
  panel(a,main,values(14,col,main),col)
 save('10-05','串行回放的网络推理与控制计算耗时','T14',sd+'。PID 无网络推理，控制计算不含仿真步进和显示')
 f,aa=make(w=9,h=4.4);a=aa[0,0];models=['D100-600','H5-S1-600','LSTM-5原训','LSTM-10原训','LSTM-25原训']
 v=[struct(tr[tr.m==m].iloc[0])[2] for m in models];a.bar_label(a.bar(models,v,color=[colors[1]]*2+[colors[3]]*3,width=.6),padding=3);a.set_ylim(0,8500);a.set_ylabel('可训练参数 (个)');grid(a)
 save('10-06','窗口长度和网络参数量','T02','同一 LSTM 在各时步共享权重。首次微调保持结构不变')
 f,aa=make(w=9,h=5.8);a=aa[0,0]
 panel(a,main,values(14,'控制P99(μs)',main),'控制计算 P99 与周期预算 (μs，对数轴)',False,None)
 a.axvline(1e6/240,ls='--',color='#414d58');a.set_xscale('log');a.set_xlim(30,6000)
 save('10-07','串行控制耗时与 240 Hz 周期预算','T14，T18','虚线为 4166.67 μs，点为各种子 P99 的均值，误差棒为样本标准差。在线并发仍有超期')
 f,aa=make(1,3,w=12.2,h=5.4)
 labs=['D100-240','D100-600','H5-S1-600','LSTM-5微调','LSTM-10微调','LSTM-25微调']
 for j,(a,(no,col)) in enumerate(zip(aa[0],[(9,'RMSE(ΔPWM)'),(12,'放宽 5 s 恢复率 (%)'),(14,'控制均值(μs)')])):
  vals=values(no,col,labs) if no!=12 else [100*pulse[(pulse.m==m)&(pulse['mode']=='放宽5s')].groupby('seed').recovered.mean().values for m in labs]
  panel(a,labs,vals,col,True,'.1f')
  if j:a.tick_params(labelleft=False)
 save('10-08','离线精度、强扰动恢复与控制计算成本','T09、T12、T14','三种子均值 ± 样本标准差。左、右越小越好，中间越高越好，分量不相加')
