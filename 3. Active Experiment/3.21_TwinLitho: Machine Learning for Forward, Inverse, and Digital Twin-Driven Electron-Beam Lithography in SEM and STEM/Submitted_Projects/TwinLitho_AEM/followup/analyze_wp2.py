"""Post-submission, unpublished. Aggregate without re-running planning or scoring."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent/'wp2'
rows=list(csv.DictReader(open(p/'scores.csv')))
methods=list(dict.fromkeys(r['method'] for r in rows))
conds=list(dict.fromkeys(r['condition'] for r in rows))
assert len(rows)==len({(r['layout'],r['condition'],r['method']) for r in rows})==6000
assert len(methods)==4 and len(conds)==25 and conds[0]=='public'
def save(name,items):
    with open(p/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
summary=[]; decisions=[]
fig,axes=plt.subplots(2,1,figsize=(15,9),sharex=True)
for ax,s in zip(axes,['fresh','held-out']):
    values={}
    for m in methods:
        part=[r for r in rows if r['split']==s and r['method']==m]
        n=48 if s=='fresh' else 12
        assert len(part)==25*n
        for c in conds+['all outside','singles','joint']:
            sub=[r for r in part if (r['range']=='out' if c=='all outside' else r['condition'] in conds[1:9] if c=='singles' else r['condition'] in conds[9:] if c=='joint' else r['condition']==c)]
            a={k:np.array([float(r[k]) for r in sub]) for k in ['IoU','Dice','mean_dose','edge_nm']}
            means={k:np.nanmean(v) if np.isfinite(v).any() else np.nan for k,v in a.items()}
            values[m,c]=means['IoU']
            summary.append(dict(status='post-submission, unpublished',split=s,method=m,condition=c,range='in' if c=='public' else 'out',N=len(sub),empty=sum(int(r['empty']) for r in sub),**means))
        x=np.arange(len(conds))
        idx=methods.index(m)
        ax.scatter(x+(idx-1.5)*.17,[values[m,c] for c in conds],color=['#a82754','#5276ac','#ab6d0f','#04796a'][idx],marker=['o','v','s','D'][idx],s=32,label=m)
    ax.set(ylim=(0,1),xlim=(-.55,24.55),ylabel='Mean IoU')
    ax.set_title(s.capitalize()+' layouts',loc='left',weight='bold')
    ax.axvspan(-.55,.5,color='#d1eee8',zorder=-1);ax.axvspan(.5,8.5,color='#fff0e3',zorder=-1)
    ax.axvline(.5,color='#536577');ax.axvline(8.5,color='#536577',ls='--')
    ax.grid(axis='y',alpha=.3)
    for c in ['public','singles','joint','all outside']:
        u=values['Selected U-Net',c];r=values['Robust physics',c]
        result=('supported' if u-r>=.05 else 'not supported') if c=='all outside' and s=='fresh' else 'descriptive'
        decisions.append(dict(status='post-submission, unpublished',split=s,conditions=c,net=u,physics35=values['Physics 35',c],matched=values['Matched physics',c],robust=r,delta=u-r,decision=result))
save('summary.csv',summary);save('decisions.csv',decisions)
axes[-1].set_xticks(range(len(conds)),conds,rotation=55,ha='right')
fig.suptitle('WP2   /   Fidelity under process shifts',fontsize=17)
fig.text(.5,.925,'Post-submission · unpublished     |     Green: in-range reference     •     Peach: single shifts     •     White: joint out-of-range draws',ha='center')
fig.subplots_adjust(top=.8,bottom=.15,hspace=.22,left=.07,right=.98)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.9),ncol=4,frameon=False)
fig.savefig(p/'iou_by_condition.png',dpi=180)
