"""Render from archived predictions and the corresponding input arrays only."""
import os
from .core import OUT,NEW,ROOT,pd,np,TYPES
os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.unicode_minus':False,'axes.titlepad':12,
                     'text.color':'#142e46','axes.labelcolor':'#142e46'})
names = ['固定阈值','孤立森林','多特征融合']
colors = ['#38689b','#ca6423','#008575']
m = pd.read_csv(OUT/'metrics.csv')
dest = OUT/'figures'


def save(fig,name):
    fig.savefig(dest/f'{name}.png',dpi=220,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def bars(data,labels,title,name):
    fig,ax = plt.subplots(figsize=(12,5),layout='constrained')
    for i,v in enumerate(data):
        b = ax.bar(np.arange(len(labels))+(i-1)*.26,v,.24,color=colors[i],label=names[i])
        ax.bar_label(b,labels=[f'{x*100:.1f}' for x in v],padding=3,fontsize=9)
    ax.set(xticks=np.arange(len(labels)),xticklabels=labels,ylim=(0,1.22),ylabel='比例（%）')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks(np.arange(0,1.01,.2))
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(ncol=3,loc='upper center',frameon=False)
    ax.set_title(title,loc='left',weight='bold')
    save(fig,name)


bars(m[['accuracy','precision','recall','f1','balanced_accuracy','fpr']].values,
     ['准确率','精确率','召回率','F1','平衡准确率','误报率 ↓'],'新种子测试  /  14 条正常与 42 条受控异常序列','01_metrics')
fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
for i,ax in enumerate(axes):
    v = m.loc[i,['tn','fp','fn','tp']].to_numpy(dtype=int).reshape(2,2)
    im = ax.imshow(v,cmap='Blues',vmin=0,vmax=42)
    for (r,c),n in np.ndenumerate(v):
        ax.text(c,r,str(n),ha='center',va='center',fontsize=20,color='white' if n>21 else '#142e46')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['正常','异常'],yticklabels=['正常','异常'],xlabel='预测类别',ylabel='实际类别',title=names[i])
fig.colorbar(im,ax=axes,label='序列数（条）',shrink=.75)
save(fig,'02_confusion')
types = pd.read_csv(OUT/'types.csv').pivot(index='method',columns='category',values='rate')
bars(types.loc[m.method,TYPES[1:]].values,['数值尖峰','关节冻结','跨模态错位'],'异常检出率  /  每类 14 条，含原样已误报的轨迹','03_types')
meta = pd.read_csv(NEW/'samples.csv')
with np.load(NEW/'signals.npz') as d:
    t,q,f = d['time_s'],d['q'],d['force']
fig,axes = plt.subplots(3,1,figsize=(11,7.5),layout='constrained',sharex=True)
for i,(ax,v,label) in enumerate(zip(axes,[q[:,:,-1],q[:,:,-1],f.sum(2)],['数值尖峰','关节冻结','接触力循环后移 0.75 s']),1):
    ax.plot(t,v[0],lw=2,color=colors[0],label='原始仿真')
    ax.plot(t,v[i],'--',lw=1.5,color=colors[1],label=label)
    if i<3:
        lo,hi = meta.loc[i,['start','stop']]
        ax.axvspan(t[lo]-.5/60,t[hi-1]+.5/60,color=colors[1],alpha=.16)
    if i==2:
        zoom = ax.inset_axes([.45,.21,.32,.39])
        zoom.plot(t,v[0],color=colors[0])
        zoom.plot(t,v[i],'--',color=colors[1])
        zoom.set_xlim(t[lo-4],t[hi+4])
        segment = v[[0,i],lo-4:hi+5]
        zoom.set_ylim(segment.min()-.005,segment.max()+.005)
        zoom.tick_params(labelsize=7)
        zoom.grid(alpha=.2)
    ax.set_ylabel('小指末关节角（rad）' if i<3 else '五指力模长之和（N）')
    ax.legend(ncol=2,loc='upper right',framealpha=.9)
    ax.grid(alpha=.16)
    ax.margins(y=.28)
axes[0].set_title('同一轨迹的三种修改  /  old_epoch40_sampled · 环境 1',loc='left',weight='bold')
axes[-1].set_xlabel('相对时间（s）')
save(fig,'04_signals')
fig,ax = plt.subplots(figsize=(9,4),layout='constrained')
for i,v in enumerate(m.mean_ms):
    ax.scatter(v,i,s=130,color=colors[i])
    ax.annotate(f'{v:.3f} ms',(v,i),xytext=(10,0),textcoords='offset points',va='center')
ax.set_xscale('log')
ax.set(yticks=range(3),yticklabels=names,ylim=(2.5,-.5),xlim=(m.mean_ms.min()/2,m.mean_ms.max()*4),
       xlabel='单序列平均检测时间（ms，对数刻度）')
ax.set_title('离线检测耗时  /  每条 180 帧，重复 5 次，含特征提取',loc='left',weight='bold')
ax.grid(axis='x',which='both',alpha=.17)
save(fig,'05_latency')


