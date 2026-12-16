"""Offline audit only. Run from the project root with .venv/bin/python -B."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path('results')
OUT = R/'convergence_review'
S, F = OUT/'statistics', OUT/'figures'
for directory in (S,F):
    directory.mkdir(parents=True,exist_ok=True)
MLP = ['D25','D50','D100','H5-S1','H5-S5','H5-S10','H5-Repeat']
LSTM = ['LSTM-5','LSTM-10','LSTM-25']
phases = ['MLP240','MLP600','原训','微调']
seeds = range(20261214,20261217)
windows = [20,50,100,200]
thresholds = [.1,.5,1,2,3,5]
curves = {}
manifest = {}
def digest(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest[str(path)] = sha
    return sha

def read(path):
    digest(path)
    return pd.read_csv(path)

def save(name,data):
    pd.DataFrame(data).to_csv(S/(name+'.csv'),index=False,encoding='utf-8-sig',na_rep='NA')

def drop(x,y):
    return 100*(1-y/x)

def trend(a):
    x=np.arange(len(a))
    return np.polyfit(x,a,1)[0]

def stats(d,w):
    a=d.tail(w)
    t,v,b=[a[k].to_numpy() for k in ('train','val','best')]
    n=len(a)
    begin,end=a.index[[0,-1]]
    def halves(x):
        return x[-(n//2):].mean()-x[:n//2].mean()
    def gain(j):
        return drop(d.best[end-j-w],d.best[end-j]) if end-j-w in d.index else np.nan
    return dict(window=w,n=n,start=begin,end=end,full=n==w,
        train_mean=t.mean(),val_mean=v.mean(),train_sd=t.std(),val_sd=v.std(),
        val_max=v.max(),val_min=v.min(),change=v[-1]-v[0],absolute_change=abs(v[-1]-v[0]),
        change_pct=-drop(v[0],v[-1]),gain_pct=gain(0),prior_gain_pct=gain(w),
        observed_best_drop_pct=drop(b[0],b[-1]),slope=trend(v),slope_pct=100*trend(v)/v.mean(),
        fit_pct=100*trend(v)*(n-1)/v.mean(),train_fit_pct=100*trend(t)*(n-1)/t.mean(),
        cv_pct=100*v.std()/v.mean(),train_half=halves(t),val_half=halves(v),
        val_half_pct=100*halves(v)/v[:n//2].mean(),gap_half=halves(v-t),
        gap_change=(v-t)[-1]-(v-t)[0],new_lows=int(a.new_low.sum()),
        ma10_fit_pct=100*trend(a.val_ma10)*(n-1)/a.val_ma10.mean(),
        up_share_pct=100*(np.diff(v)>0).mean(),
        residual_cv_pct=100*np.std(v-trend(v)*np.arange(n))/v.mean(),
        worst_above_best_pct=100*max(v/b-1))

def check_stop(d):
    for i in range(25,len(d),25):
        over=False
        if i>=75 and i-d.best_cycle[i]>=75:
            t,v=[d[k].loc[i-74:i].to_numpy().reshape(3,25).mean(axis=1) for k in ['train','val']]
            over=t[0]>t[1]>t[2] and v[0]<v[1]<v[2] and t[2]<=.99*t[0] and v[2]>=1.01*v[0]
        plateau=False
        if i%100==0:
            g=drop(d.best[i-100],d.best[i])
            assert np.isclose(g,100*d.window_gain[i])
            plateau=i>=200 and d.floor_cycles[i]>=40 and max(g,drop(d.best[i-200],d.best[i-100]))<.5
        reason='overfit' if over else 'plateau' if plateau else 'budget' if i==600 else ''
        assert reason==('' if pd.isna(d.stop[i]) else d.stop[i])
    return reason

def training():
    summaries,tail,grid,blocks,archive=[],[],[],[],[]
    for p,phase in enumerate(phases):
        for group in (MLP if p<2 else LSTM):
            for seed in seeds:
                model=f'{group}_{seed}'
                key=(phase,group,seed)
                sub=['phase5','phase5_extra','phase6','phase6_extra'][p]
                if p==0 and model=='D100_20261214':
                    sub='phase3'
                folder=R/sub/'train'
                ck=Path('checkpoints')/sub
                if sub!='phase3':
                    folder/=model
                    ck/=model
                log=R/sub/'train.log' if p<2 else (folder.parent if p==3 else R/sub)/(model+'.log')
                digest(log)
                path=folder/'history.csv'
                d=read(path).rename(columns=dict(epoch='cycle',train_loss='train',val_loss='val',grad_norm_max='grad_max')).set_index('cycle')
                digest(folder/'summary.json')
                m=json.loads((folder/'summary.json').read_text())
                assert digest(ck/'best.pt')==m['checkpoint_sha256']
                first=int(p!=3)
                n=d.index[-1]
                assert n==m.get('cycles',m.get('epochs')) and list(d.index)==list(range(first,n+1))
                assert np.isfinite(d[['train','val','lr','grad_max']]).all().all()
                assert (d[['train','val','lr']]>0).all().all()
                assert m.get('updates',n*172)==n*172
                if 'updates' in d:
                    assert (d.updates==d.index*172).all()
                best=d.val.idxmin()
                assert best==m.get('best_cycle',m.get('best_epoch')) and d.val[best]==m['best_val'] and d.train[best]==m['best_train']
                d['best']=d.val.cummin()
                d['new_low']=d.best.diff()<0
                for k in ['train','val']:
                    d[k+'_ma10']=d[k].rolling(10,min_periods=1).mean()
                floor=int((d.lr.loc[1:]==1e-5).sum())
                budget=[240,600,600,600][p]
                stop='early' if n<budget else 'budget'
                if p==3:
                    old=curves[phases[2],group,seed]
                    assert (old.loc[old.val.idxmin(),['train','val']]==d.loc[0,['train','val']]).all()
                    assert np.array_equal(d.best,d.best_val) and d.grad_finite.all()
                    assert np.array_equal(d.floor_cycles,(d.lr==1e-5).cumsum())
                    assert np.array_equal(d.lr.to_numpy()[1:],d.next_lr.to_numpy()[:-1])
                    assert np.array_equal(d.best_cycle,np.maximum.accumulate(d.index*d.new_low))
                    stop=check_stop(d)
                    assert stop==m['stop']
                    past=R/sub/'interrupted_20261215'/'train'/model/'history.csv'
                    if past.exists():
                        previous=read(past).set_index('cycle')
                        cols=['train','val','lr','updates','best_cycle']
                        assert np.array_equal(previous[cols],d.loc[previous.index,cols])
                        archive.append(dict(model=model,last_cycle=previous.index[-1],included=False))
                else:
                    np.testing.assert_allclose(d.lr,1e-5+.5*(.001-1e-5)*(1+np.cos(np.pi*(d.index-1)/budget)),rtol=1e-11)
                curves[key]=d
                info=dict(phase=phase,model=group,seed=seed)
                rec=dict(**info,cycles=n,passes=n*({'D25':4,'D50':2}.get(group,1)),updates=n*172,
                    first_cycle=first,train_start=d.train[first],val_start=d.val[first],train_end=d.train[n],
                    val_end=d.val[n],best_val=d.val[best],best_cycle=best,best_train=d.train[best],
                    train_drop_pct=drop(d.train[first],d.train[n]),val_drop_pct=drop(d.val[first],d.val[n]),
                    gap_start=d.val[first]-d.train[first],gap_end=d.val[n]-d.train[n],gap_best=d.val[best]-d.train[best],
                    end_minus_best=d.val[n]-d.val[best],above_pct=-drop(d.val[best],d.val[n]),last_lr=d.lr[n],
                    floor_cycles=floor,stop=stop,strict=('通过' if stop=='plateau' else '未过') if p==3 else '不适用',
                    grad_max=d.grad_max.max(),history=str(path),log=str(log),checkpoint=str(ck/'best.pt'))
                if p==3:
                    rec.update(both_cycles=n+old.index[-1],both_updates=172*(n+old.index[-1]),source_cycle=old.val.idxmin(),
                               tuned_best_drop_pct=drop(d.val[0],d.val[best]))
                for w in windows:
                    r=stats(d,w)
                    tail.append({**info,**r})
                    rec['gain'+str(w)]=r['gain_pct']
                    for k in ['fit_pct','train_fit_pct','cv_pct','residual_cv_pct','val_half_pct','ma10_fit_pct','new_lows']:
                        rec[k+str(w)]=r[k]
                    if w==100:
                        rec['prev100']=r['prior_gain_pct']
                    if w!=20:
                        for count in (1,2):
                            g=r['gain_pct'] if count==1 else np.maximum(r['prior_gain_pct'],r['gain_pct'])
                            for limit in thresholds:
                                grid.append(dict(**info,windows=count,width=w,threshold_pct=limit,max_gain_pct=g,
                                    passed=int(g<limit) if np.isfinite(g) else np.nan))
                for j,a in enumerate(np.array_split(np.arange(1,n+1),3)):
                    seg=d.loc[a]
                    blocks.append(dict(**info,third=j+1,start=a[0],end=a[-1],train_mean=seg.train.mean(),val_mean=seg.val.mean(),
                        train_slope=trend(seg.train),val_slope=trend(seg.val),ma10_slope=trend(seg.val_ma10),
                        min_val=seg.val.min(),max_val=seg.val.max()))
                rec['gain60']=drop(d.best[n-60],d.best[n])
                summaries.append(rec)
    assert len(archive)==7 and len(curves)==60
    save('interrupted',archive)
    save('thirds',blocks)
    save('windows',tail)
    save('training',summaries)
    grid=pd.DataFrame(grid)
    save('sensitivity',grid)
    count=grid.groupby(['phase','windows','width','threshold_pct']).passed.agg(['sum','count','size']).reset_index()
    save('counts',count)
    return pd.DataFrame(summaries),count


def control(train):
    five=R/'phase5_extra'/'stats'
    six=R/'phase6_extra'/'stats'
    a=read(six/'cases.csv')
    other=read(five/'cases.csv')
    other=other[~other.controller.isin(a.controller) & (other.suite=='fixed')].copy()
    other['stage']='original'
    allruns=pd.concat([a,other],ignore_index=True)
    fixed=allruns.query("suite=='fixed'").copy()
    fixed=fixed[fixed.family.str.startswith('G') | (fixed.family=='ID')]
    fixed['core']=fixed.controller.isin(a.controller)
    assert not fixed.duplicated(['stage','controller','code','horizon']).any()
    assert (fixed.groupby(['stage','controller']).size()==68).all()
    masks=fixed.groupby(['family','id','code','horizon']).complete.agg(['size','sum','min']).reset_index()
    assert len(masks)==68 and (masks['size']==61).all()
    core=fixed[fixed.core].groupby(['code','horizon']).complete.min()
    masks['core_complete']=[core.loc[r.code,r.horizon] for r in masks.itertuples()]
    save('matched',masks)
    common=set(masks[masks['min']==1].code)
    primary=set(masks[masks.core_complete==1].code)
    assert len(primary)==62 and masks.code.nunique()==68
    offline=read(six/'offline.csv').query("partition=='all' and label=='test' and method=='bounded' and axis=='all'")
    mlp=read(five/'offline.csv').set_index('model')
    serial=read(R/'phase6/stats/serial.csv')
    serial=pd.concat([serial[~serial.group.isin(LSTM)].assign(stage='original'),read(six/'serial.csv')])
    closed=read(six/'closed.csv')
    rows=[]
    def pooled(d):
        return np.sqrt(np.average(d.rmse**2,weights=d.frames))
    for (stage,name),d in fixed.groupby(['stage','controller']):
        group=d.group.iloc[0]
        seed=int(d.seed.iloc[0])
        phase=('微调' if stage=='tuned' else '原训') if group in LSTM else 'PID' if group=='PID' else 'MLP'+group[-3:]
        model=group[:-4] if phase.startswith('MLP') else group
        i=d[d.family=='ID']
        g=d[d.family!='ID']
        assert len(i)==30 and i.complete.sum()==30 and len(g)==38
        pulse=allruns.query("stage==@stage and controller==@name and suite=='relaxed' and horizon==5")
        assert len(pulse)==(16 if d.core.iloc[0] else 0)
        time=serial.query("stage==@stage and controller==@name")
        action=np.nan
        if model!='PID':
            if phase.startswith('MLP'):
                action=mlp.loc[f'{model}_{seed}','old_rmse' if phase=='MLP240' else 'new_rmse']
            if d.core.iloc[0]:
                score=offline.query("stage==@stage and controller==@name").rmse.item()
                if phase.startswith('MLP'):
                    assert np.isclose(action,score)
                action=score
        settled=i.dropna(subset=['settle_s'])
        steady=i.dropna(subset=['steady'])
        r=dict(phase=phase,model=model,seed=seed,action=action,id_rmse=pooled(i),id_pass=i.success.sum(),
               id_complete=i.complete.sum(),g_pass=g.success.sum(),g_complete=g.complete.sum(),
               g_all=pooled(g[g.code.isin(common)]),g_core=pooled(g[g.code.isin(primary)]) if d.core.iloc[0] else np.nan,
               recovery=pulse.recovered.sum() if len(pulse) else np.nan,clip=np.average(i.clip_pct,weights=i.frames),
               pwm=np.average(i.pwm_clip_pct,weights=i.frames),rpm=np.average(i.rpm_clip_pct,weights=i.frames),
               settle_s=np.average(settled.settle_s,weights=settled.segments),settle_n=settled.segments.sum(),
               settle_cases=len(settled),steady=np.sqrt(np.average(steady.steady**2,weights=steady.segments)),
               steady_n=steady.segments.sum(),us=time.control_mean_us.item() if len(time) else np.nan,
               p99_us=time.control_p99_us.item() if len(time) else np.nan)
        if d.core.iloc[0]:
            ref=closed.query("stage==@stage and controller==@name").set_index('label')
            np.testing.assert_allclose([r[k] for k in ['id_rmse','g_core','recovery','settle_s','steady','clip']],
                [ref.loc['ID','rmse'],ref.loc['G','rmse'],ref.loc['relaxed_5s','recovery_n'],*ref.loc['ID',['settle_s','steady','clip_pct']].tolist()])
        rows.append(r)
    data=pd.DataFrame(rows)
    for k,n in [('id_pass',30),('id_complete',30),('g_pass',38),('g_complete',38),('recovery',16)]:
        data[k+'_pct']=100*data[k]/n
    data['pid_gap']=data.id_rmse-data.loc[data.model=='PID','id_rmse'].item()
    save('control',data)
    means=data.drop(columns=['seed']).groupby(['phase','model']).mean().reset_index()
    save('control_means',means)
    save('control_sd',data.drop(columns=['seed']).groupby(['phase','model']).std().reset_index())
    full=train.merge(data,on=['phase','model','seed'],validate='one_to_one')
    assert len(full)==60
    keys=['model','seed']
    metrics=['best_val',*data.columns[3:]]
    pairs=[]
    for before,after in zip(phases[::2],phases[1::2]):
        x,y=[full[full.phase==p].set_index(keys)[metrics] for p in [before,after]]
        diff=y-x
        for k in ['best_val','action','id_rmse']:
            diff[k+'_drop_pct']=drop(x[k],y[k])
        pairs.append(diff.reset_index())
    delta=pd.concat(pairs)
    save('paired',delta)
    save('paired_mean_sd',delta.drop(columns='seed').groupby('model').agg(['mean','std']).T.rename_axis(['metric','statistic']).reset_index())
    return full,means,delta


# Retrospective interpretations for these archived runs only, in seed order.
# No threshold search, model selection, or new stopping logic.
judgments={
    'MLP240':dict(zip(MLP,['DDD','BBB','BBB','CCC','CCC','CCC','BBB'])),
    'MLP600':dict(zip(MLP,['DDD','BBB','BAB','BBB','BBB','BBB','DBB'])),
    '原训':dict.fromkeys(LSTM,'BBB'),
    '微调':dict(zip(LSTM,['CCC','ABB','CCC']))
}
def assessment(full):
    rows=[]
    for x in full.itertuples():
        p,m,s=x.phase,x.model,x.seed
        grade=judgments[p][m][s-seeds[0]]
        risk='未见持续背离'
        note='末段减速，长窗仍有改善'
        advice='暂不追加'
        if p=='MLP240' and grade=='C':
            note='真实历史输入，长短窗同降'
            advice='已做独立长预算对照'
        if p=='MLP240' and m=='D100':
            note='短窗趋平，独立长预算仍获益'
        if p=='MLP600':
            note='近期新低稀少，仍有波动或缓降'
        if m=='D25':
            risk='有背离迹象'
            note='训练下降，验证回升，差距扩大'
            advice='保留最佳，先查泛化'
        if p=='MLP600' and m=='D100':
            if s%100==15:
                note='百轮与短窗均平缓，波动小'
            if s%100==16:
                risk='末值回升，均值未持续升'
                note='60轮无新低，末值弱于最佳'
        if grade=='D' and m!='D25':
            note='历史最佳持平，原值明显震荡'
            advice='先查波动'
        if p=='原训':
            note='原调度末段趋平，另有微调收益'
            advice='已做微调对照'
        if p=='微调':
            note={'LSTM-5':['两窗均降，近期再创新低','百轮趋势和半窗均值同降','短窗放缓，百轮仍降'],
                  'LSTM-10':['两窗低增益，低波动，达原判据','百轮缓降，短窗趋平','接近平台，5007 新越界'],
                  'LSTM-25':['最佳改善放缓，原值仍降','末值反弹，均值仍降','末轮最优，新增两次越界']}[m][s-seeds[0]]
            if grade=='C':
                advice='仅追求离线极限时考虑' if m!='LSTM-25' or s%100!=16 else '先查越界，再评估离线收益'
        evidence=f'{note}。末50轮训练/验证拟合 {x.train_fit_pct50:+.2f}%/{x.fit_pct50:+.2f}%，末值高出最佳 {abs(x.above_pct):.2f}%'
        rows.append(dict(阶段=p,模型=m,种子=s,实际周期=x.cycles,最佳轮=x.best_cycle,更新=x.updates,
            最佳验证=x.best_val,末轮验证=x.val_end,改善50_pct=x.gain50,改善100_pct=x.gain100,改善200_pct=x.gain200,
            CV50_pct=x.cv_pct50,CV100_pct=x.cv_pct100,拟合100_pct=x.fit_pct100,过拟合=risk,
            原严格判据=x.strict,分类=grade,平台证据=dict(A='充分',B='局部趋稳',C='不足',D='受背离或波动影响')[grade],
            后期趋势=dict(A='平缓',B='趋平或缓降',C='明确下降',D='背离或震荡')[grade],
            建议=advice,判断依据=evidence,演示=f'常规可用 {x.id_pass}/30，泛化 {x.g_pass}/38 完整 {x.g_complete}/38',
            曲线=['mlp240','mlp600','original','tuned'][phases.index(p)]+'_tail.png'))
    table=pd.DataFrame(rows)
    save('assessment',table)
    save('grades',pd.crosstab(table.阶段,table.分类).reindex(columns=list('ABCDE'),fill_value=0).reset_index())
    md=[]
    for p in phases:
        md.extend(['### '+p+' 逐项复查','',
                   '|模型 / 种子|实际 / 最佳轮|最佳 / 最终 MSE|G50 / G100 / G200 (%)|CV50 (%)|过拟合|原严格|分类|训练建议|判断依据|',
                   '|---|---|---|---|---|---|---|---|---|---|'])
        for a in table[table.阶段==p].itertuples():
            gains=' / '.join(f'{g:.2f}' if pd.notna(g) else '缺失' for g in (a.改善50_pct,a.改善100_pct,a.改善200_pct))
            md.append(f'|{a.模型} / {a.种子%100}|{a.实际周期} / {a.最佳轮}|{a.最佳验证:.6f} / {a.末轮验证:.6f}|{gains}|{a.CV50_pct:.2f}|{a.过拟合}|{a.原严格判据}|**{a.分类}**|{a.建议}|{a.判断依据}|')
        md.append('')
    return '\n'.join(md)

if __name__=='__main__':
    import sys
    train,counts=training()
    full,means,delta=control(train)
    details=assessment(full)
    save('sources',[dict(path=p,sha256=h) for p,h in sorted(manifest.items())])
    report=Path('docs/CONVERGENCE_REVIEW.md')
    if report.exists():
        text=report.read_text()
        start,end='<!-- assessment -->','<!-- /assessment -->'
        if start in text and end in text:
            report.write_text(text.split(start)[0]+start+'\n\n'+details+'\n'+end+text.split(end)[1])
    if '--tables-only' not in sys.argv:
        import convergence_figures
        convergence_figures.make(F,curves,phases,MLP,LSTM,seeds,train,counts,delta)
