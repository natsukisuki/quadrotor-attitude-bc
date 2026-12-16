"""只读核对归档关键指标、数据划分、步前评分与历史记录。"""
from data import *
def tab(i):return read(next(T.glob(f'{i:02d}_*.csv')))
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)
for x in read(C/'sources.csv').itertuples():
 assert sha(Path(x.path))==x.sha256,x.path
print('复查来源哈希一致 215',flush=True)
split=js(D/'index/splits.json')
assert set(split['train25'])<set(split['train50'])<set(split['train'])
assert sorted(sum([split[k] for k in ['train','val','test']],[]))==list(range(300))
assert (tr.phase.value_counts().to_dict()=={'MLP240':21,'MLP600':21,'微调':9,'原训':9})
for x in tr.itertuples():
 conf=js(Path(x.checkpoint).parent/'config.json')
 assert conf['parameters']==struct(x)[2]
 eq(conf['best_val'],x.best_val)
 assert conf['best_epoch']==x.best_cycle
a=tab(9).query("口径=='单种子'")
for x in read(R/'phase5/stats/training.csv').itertuples():
 eq(a[(a.模型==x.group+'-240')&(a.种子==x.seed)].iloc[0,4],x.offline_rmse)
for x in read(B/'offline.csv').itertuples():
 eq(a[(a.模型==x.group+'-600')&(a.种子==int(x.model[-8:]))].iloc[0,4],x.new_rmse)
for x in read(S/'offline.csv').query("partition=='all' and method=='bounded' and axis=='all'").itertuples():
 eq(a[(a.模型==name(x.group,x.stage))&(a.种子==x.seed)].iloc[0,3:8].to_numpy(float),[x.mse,x.rmse,x.mae,x.p95,x.max_abs])
for x in read(S/'closed.csv').query("label in ('ID','G')").itertuples():
 q=(ids if x.label=='ID' else gen);q=q[(q.m==name(x.group,x.stage))&(q.seed==x.seed)]
 assert len(q)==x.cases and q.success.sum()==x.passed and q.complete.sum()==x.complete_count
 eq(pooled(q if x.label=='ID' else q[q.id.isin(common)]),x.rmse)
print('训练与固定对照复核通过',flush=True)
assert len(cases)==7636 and len(cases.src.unique())==7140
for f,q in cases.groupby('src'):
 with np.load(f) as z:
  e=np.rad2deg(z['state'][:,7:10]-z['target']);u=z['u'];y=z['next_state'];clip=z['axis_clip']
  assert np.abs(u).max()<=3200
  for x in q.itertuples():
   n=int(x.frames);assert min(len(e),round(x.horizon*240))==n
   err=e[:n]
   eq([np.mean(err**2)**.5,np.mean(abs(err)),np.mean(np.diff(u[:n],axis=0)**2)**.5,100*clip[:n].any(1).mean()],[x.rmse,x.mae,x.delta_u,x.clip_pct])
   if x.suite in ['strict','relaxed']:
    assert bool(x.recovered)==bool(x.complete and np.max(abs(np.rad2deg(y[n-48:n,7:10])))<=1)
   if x.suite=='fixed':
    if x.kind in ['sine','random']:ok=x.rmse<=5
    elif x.kind=='hold':ok=np.max(abs(err))<=1
    else:ok=x.complete and all(abs(v[-48:]).max()<=1 for v in np.split(err,4 if x.kind in ['single','multi'] else 1))
    assert bool(x.success)==bool(x.complete and ok),f
print('7140 条源文件与 7636 行评分一致')
