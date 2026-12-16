"""Draw the review from logged values only. Called by convergence_review.py."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

navy,blue,orange,green,grey='#16304A','#166898','#C04C21','#007464','#556579'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AFBECA',
    'axes.labelcolor':navy,'text.color':navy,'xtick.color':grey,'ytick.color':grey,
    'font.size':10,'axes.titlesize':11,'axes.grid':True,'grid.alpha':.22,
    'axes.axisbelow':True,'path.simplify':False,'pdf.fonttype':3})
def page(r,c,w,h,title,note,legend=None):
    fig,axes=plt.subplots(r,c,figsize=(w,h),squeeze=False)
    fig.text(.06,1-.34/h,title,fontsize=16,weight='bold')
    fig.text(.06,1-.65/h,note,fontsize=10,color=grey)
    fig.subplots_adjust(left=.075,right=.98,bottom=.62/h,top=1-(1.49 if legend else 1.1)/h,hspace=.45,wspace=.26)
    if legend:
        fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.05,1-.72/h),ncol=6,frameon=False,fontsize=9)
    return fig,axes

def dump(folder,fig,name,x='阶段内验证周期',y='标准化 MSE'):
    if x:
        fig.supxlabel(x,y=.016,fontsize=10)
    if y:
        fig.supylabel(y,x=.006,fontsize=10)
    for ext in ['png','pdf']:
        fig.savefig(folder/(name+'.'+ext),dpi=320)
    plt.close(fig)

def lines(val=False):
    labels=[('验证原值',orange,.65),('验证 10 轮均值',orange,1.7),('历史最佳',green,1.35)]
    if not val:
        labels=[('训练原值',blue,.65),('训练 10 轮均值',blue,1.7)]+labels
    return [Line2D([],[],color=c,lw=w,label=k,alpha=.65 if w<1 else 1) for k,c,w in labels]+[
        Line2D([],[],ls='',marker='*',color=navy,ms=10,label='最佳验证轮')]

def draw(ax,d,tail=False,log=False,offset=0,val=False):
    sub=d.tail(200) if tail else d
    x=sub.index+offset
    for k,c in [('train',blue),('val',orange)]:
        if k=='train' and val:
            continue
        ax.plot(x,sub[k],color=c,lw=.68,alpha=.69)
        ax.plot(x,sub[k+'_ma10'],color=c,lw=1.45)
    ax.step(x,sub.best,where='post',color=green,lw=1.15)
    b=d.val.idxmin()
    ax.scatter([b+offset],[d.val[b]],marker='*',s=82,color=navy,edgecolor='white',lw=.45,zorder=6)
    if log:
        ax.set_yscale('log')
    ax.tick_params(labelsize=8.5)
    ax.margins(x=.03,y=.11)
    return b

def make(folder,curves,phases,mlp,lstm,seeds,train,counts,delta):
    for log in [False,True]:
        scale='对数' if log else '线性'
        suffix='_log' if log else ''
        d=curves[phases[0],'D100',seeds[0]]
        fig,ax=page(1,2,11,4.9,'基础 MLP   /   D100 · 20261214',
            '同一份训练记录，左图为全程（'+scale+'纵轴），右图为末 50 轮验证细节（线性）。第 211 轮为冻结检查点。',lines())
        draw(ax[0,0],d,log=log)
        ax[0,0].set_title('240 个验证周期  ·  最佳 211')
        draw(ax[0,1],d.tail(50),val=True)
        ax[0,1].set_title('第 191–240 轮  ·  验证与历史最佳')
        dump(folder,fig,'base'+suffix)
        for p in [0,1,2]:
            groups=mlp if p<2 else lstm
            fig,ax=page(len(groups),3,13,2.35*len(groups)+1.9,
                ['MLP   /   240 轮预算','MLP   /   600 轮预算','LSTM   /   原始训练'][p]+'   ·   '+scale+'纵轴',
                '从头训练，横轴截至各自实际停止轮。标题为模型、种子后两位及最佳轮。各格纵轴独立。',lines())
            for i,g in enumerate(groups):
                for j,s in enumerate(seeds):
                    b=draw(ax[i,j],curves[phases[p],g,s],log=log)
                    ax[i,j].set_title(f'{g}  /  {s%100}     最佳 {b}')
            dump(folder,fig,['mlp240','mlp600','original'][p]+suffix)
        for group in lstm:
            fig,ax=page(3,2,11.6,9.2,group+'   /   原始训练与低学习率微调   ·   '+scale+'纵轴',
                '两列分界处回载左侧最优权重，重建 Adam。右侧从第 0 轮重新计数，纵轴按各自损失范围显示。',lines())
            for i,s in enumerate(seeds):
                for j in range(2):
                    b=draw(ax[i,j],curves[phases[j+2],group,s],log=log)
                    ax[i,j].set_title(f'{s}   /   {phases[j+2]}    最佳 {b}')
            fig.add_artist(Line2D([.53,.53],[.06,.86],transform=fig.transFigure,color=grey,ls='--',lw=.9))
            dump(folder,fig,group+suffix)
    for p in range(4):
        groups=mlp if p<2 else lstm
        fig,ax=page(len(groups),3,13,2.4*len(groups)+1.9,
            phases[p]+'   /   末 200 轮验证与历史最佳',
            '只显示该阶段最后 200 个验证点，记录不足时展示全程。原始验证值和均值共用线性纵轴。',lines(True))
        for i,g in enumerate(groups):
            for j,s in enumerate(seeds):
                b=draw(ax[i,j],curves[phases[p],g,s],tail=True,val=True)
                ax[i,j].set_title(f'{g}  /  {s%100}     最佳 {b}')
        dump(folder,fig,['mlp240','mlp600','original','tuned'][p]+'_tail')
        fig,ax=page(len(groups),3,13,2.35*len(groups)+1.9,
            phases[p]+'   /   末 200 轮训练与验证',
            '周期不足时显示全部记录。各格纵轴独立，使用本阶段历史计算均值和最优值。',lines())
        for i,g in enumerate(groups):
            for j,s in enumerate(seeds):
                b=draw(ax[i,j],curves[phases[p],g,s],tail=True)
                ax[i,j].set_title(f'{g}  /  {s%100}     最佳 {b}')
        dump(folder,fig,['mlp240','mlp600','original','tuned'][p]+'_both')
    fig,ax=page(2,3,12.5,7,'延长预算的 MLP   /   从头训练',
        '两组均按 600 轮上限独立初始化。纵轴对数，星号为最佳验证点，曲线止于实际停止轮。',lines())
    for i,g in enumerate(['D100','H5-S1']):
        for j,s in enumerate(seeds):
            d=curves[phases[1],g,s]
            b=draw(ax[i,j],d,log=True)
            ax[i,j].set_title(f'{g}  /  {s%100}    最佳 {b}   结束 {d.index[-1]}')
    dump(folder,fig,'extended')
    for mode in ['best' ,'lr','stages']:
        desc={'best':'逐轮验证与历史最佳','lr':'实际学习率','stages':'训练与验证全程'}[mode]
        fig,axes=page(3,3,13,9.5,'九个 LSTM   /   '+desc,
            '虚线左为原训，右为回载最佳权重并重建 Adam 后的微调。横轴各段分别计数，纵轴对数。标题标注原训和微调最佳轮。',
            lines(mode=='best') if mode!='lr' else None)
        for i,g in enumerate(lstm):
            for j,s in enumerate(seeds):
                ax=axes[i,j]
                d,e=[curves[p,g,s] for p in phases[2:]]
                n=d.index[-1]
                ax.axvspan(n+5,n+610,color='#E5F4F1',alpha=.75)
                ax.axvline(n+5,color=grey,ls='--',lw=1)
                for a,off in [(d,0),(e,n+10)]:
                    if mode=='lr':
                        ax.step(a.index[1 if off else 0:]+off,a.lr.loc[1:],color=blue if not off else green,where='post')
                        ax.set_yscale('log')
                        ax.set_ylim(8e-6,.0013)
                    else:
                        draw(ax,a,log=True,offset=off,val=mode=='best')
                ax.set_xticks([1,300,n+5,n+310,n+610],['1','300',f'{n} / 0','300','600'],fontsize=8)
                ax.set_title(f'{g}  /  {s%100}     最佳 {d.val.idxmin()}  |  {e.val.idxmin()}')
        dump(folder,fig,mode,y='本轮学习率' if mode=='lr' else '标准化 MSE')
    fig,axes=page(1,2,11,5,'MLP   /   学习率与实际停止轮','曲线为实际使用的余弦学习率，圆点为停止轮。相同预算下重叠的曲线遵循同一调度。')
    for ax,p in zip(axes[0],phases):
        for g in mlp:
            for s in seeds:
                d=curves[p,g,s]
                ax.plot(d.index,d.lr,color=blue,lw=1)
                ax.scatter(d.index[-1],d.lr.iloc[-1],s=16,color=orange,zorder=4)
        ax.set_yscale('log')
        ax.set_title(p)
    dump(folder,fig,'mlp_lr',y='本轮学习率')
    fig,ax=page(1,1,11,5.2,'微调末段   /   不同窗口的历史最佳改善',
        '从窗口前一轮的历史最佳算起，改善为正。每组三个种子按 14、15、16 排列。')
    a=ax[0,0]
    data=train[train.phase=='微调']
    for j,(w,c) in enumerate(zip([20,50,100,200],[grey,blue,green,orange])):
        a.bar(np.arange(9)+(j-1.5)*.19,data['gain'+str(w)],.18,color=c,label=f'{w} 轮')
    a.set_xticks(range(9),[f'{r.model} / {r.seed%100}' for r in data.itertuples()],rotation=0,fontsize=9)
    a.set_ylim(top=8.7)
    a.legend(ncol=4,frameon=False)
    dump(folder,fig,'gains',x='',y='最佳验证 MSE 改善（%）')
    for rep in [1,2]:
        fig,axes=page(2,2,11,6.8,'敏感性分析   /   '+('末单窗' if rep==1 else '连续两个不重叠窗口'),
            '数字为通过数 / 有效数，颜色越深通过比例越高。缺少窗前基线时剔出分母。无学习率限制，阈值仅作事后比较。')
        for ax,p in zip(axes.flat,phases):
            q=counts.query("phase==@p and windows==@rep")
            a,b=[q.pivot(index='width',columns='threshold_pct',values=k) for k in ['sum','count']]
            ax.grid(False)
            ax.imshow(a/b,cmap='GnBu',vmin=0,vmax=1,aspect='auto')
            ax.set_title(p)
            ax.set_xticks(range(6),[f'{t:g}%' for t in a.columns])
            ax.set_yticks(range(3),[f'{t} 轮' for t in a.index])
            for (i,j),n in np.ndenumerate(b.values):
                x=int(a.iloc[i,j])
                ax.text(j,i,f'{x}/{n}' if n else '缺失',ha='center',va='center',color='white' if n and x/n>.62 else navy)
        dump(folder,fig,'heat'+str(rep),x='每窗相对改善阈值（严格小于）',y='单窗长度')
    fig,axes=page(1,3,13,6,'训练收益   /   验证、离线动作和常规闭环',
        '各列横轴独立，正值表示改善。圆点为同种子配对，菱形为三种子均值。MLP 比较两套预算，LSTM 比较微调前后。')
    groups=mlp+lstm
    for j,(k,t) in enumerate(zip(['best_val','action','id_rmse'],['最佳验证 MSE','限幅动作 RMSE','姿态跟踪 RMSE'])):
        ax=axes[0,j]
        ax.axvline(0,color=grey,lw=.9)
        for i,g in enumerate(groups):
            v=delta.loc[delta.model==g,k+'_drop_pct']
            ax.scatter(v,i+np.array([-.16,0,.16]),color=blue if i<7 else orange,s=23)
            ax.scatter(v.mean(),i,marker='D',color=navy,edgecolor='white',s=44)
        ax.set_yticks(range(10),groups if j==0 else ['']*10)
        ax.invert_yaxis()
        ax.set_title(t)
    dump(folder,fig,'benefit',x='相对下降（%）',y='')
