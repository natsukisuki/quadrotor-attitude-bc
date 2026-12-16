"""从项目根运行。读取冻结结果，不导入训练器或仿真器。"""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
A=Path('experiment_archive'); T=A/'tables'; R=Path('results')
D=Path('datasets/phase2/formal'); C=R/'convergence_review/statistics'; S=R/'phase6_extra/stats'; B=R/'phase5_extra/stats'
read=pd.read_csv
def js(p): return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
kinds=dict(settle='初始镇定',single='单轴阶跃',multi='多轴阶跃',sine='正弦跟踪',random='随机组合')
examples=[15,46,7,203,194]
families=dict(zip(['G0'+str(i) for i in range(1,8)],'大初偏 大阶跃 高频正弦 长保持 脉冲 惯量 噪声'.split()))
def name(g,stage):return g+('微调' if stage=='tuned' else '原训') if g.startswith('LSTM') else g
def tag(x):return name(x.model,'tuned' if x.phase=='微调' else 'original') if 'LSTM' in x.model else x.model+'-'+x.phase[-3:]
def path(x):
 f=R/('phase6_extra' if x.stage=='tuned' else 'phase6' if x.group.startswith('LSTM') else 'phase5_extra')/'runs'/x.controller/(x.code+'.npz')
 if not f.exists() and x.controller.startswith('old_'):f=R/'phase5/runs'/x.controller[4:]/(str(int(x.id))+'.npz')
 assert f.exists(),f
 return str(f)
g=read(S/'cases.csv'); b=read(B/'cases.csv')
cases=pd.concat([g,b[~b.group.isin(g.group)].assign(stage='original')],ignore_index=True)
cases['m']=[name(x.group,x.stage) for x in cases.itertuples()]
cases['src']=[path(x) for x in cases.itertuples()]
cases.seed=cases.seed.astype(int)
ids=cases.query("family=='ID'"); gen=cases.query("suite=='fixed' and family.str.startswith('G')")
common=sorted(gen.groupby('id').complete.min().loc[lambda x:x==1].index.astype(int))
assert len(common)==32 and len(gen)==61*38 and len(ids)==61*30
def pooled(q,col='rmse',w='frames'):
 return np.sqrt(np.average(q[col]**2,weights=q[w])) if len(q) else np.nan
def history(p):
 return read(p).rename(columns={'train_loss':'train','val_loss':'val','epoch':'cycle'})
tr=read(C/'training.csv');tr['m']=[tag(x) for x in tr.itertuples()]
assess=read(C/'assessment.csv')
def pred(x):
 f=x.model+'_'+str(x.seed)
 if x.phase=='MLP240':return R/'phase5/runs'/f/'offline.npz' if 'phase3' not in x.history else R/'phase3/test/predictions.npz'
 if x.phase=='MLP600':return R/'phase5_extra/runs'/('new_'+f)/'offline.npz'
 return R/('phase6_extra' if x.phase=='微调' else 'phase6')/'offline'/f/'predictions.npz'
def struct(x):
 l=x.model.startswith('LSTM');h=int(x.model.split('-')[1]) if l else 5 if x.model.startswith('H') else 1
 stride=0 if 'Repeat' in x.model or h==1 else int(x.model.split('-S')[1]) if '-S' in x.model else 1
 return h,stride,5603 if l else 4995 if h==1 else 7299
def cost():
 a=read(R/'phase6/stats/serial.csv'); a=a[~a.group.str.startswith('LSTM')].assign(stage='original')
 t=pd.concat([a,read(S/'serial.csv')],ignore_index=True)
 t['m']=[name(x.group,x.stage) for x in t.itertuples()]
 return t
pulse=cases.query("suite in ['strict','relaxed']").copy()
pulse['mode']=np.where(pulse.suite=='strict','严格2s',np.where(pulse.horizon==2,'放宽2s','放宽5s'))
noise=cases.query("suite=='noise'").copy()
main=['PID','D100-240','H5-S1-240','D100-600','H5-S1-600']+['LSTM-'+str(h)+z for z in ('原训','微调') for h in (5,10,25)]
base='D100-240'; ss=20261214
def failsets():
 for i in [168,194,5007,5026,5022,5023,5011,5019]:
  code={5011:'relaxed_5011_1.9',5019:'noise_5019_N3'}.get(i,f'fixed_{i}_0')
  q=cases[(cases.code==code)&((cases.suite!='relaxed')|(cases.horizon==5))]
  seed=ss+1 if i==5011 else ss+2
  want=[('PID',0),(base,ss)] if i<500 else [('PID',0),('LSTM-25原训',seed),('LSTM-25微调',seed)]
  if i==5019:want=[('PID',0),(base,ss),('LSTM-10微调',ss)]
  yield i,[q[(q.m==m)&(q.seed==n)].iloc[0] for m,n in want]
