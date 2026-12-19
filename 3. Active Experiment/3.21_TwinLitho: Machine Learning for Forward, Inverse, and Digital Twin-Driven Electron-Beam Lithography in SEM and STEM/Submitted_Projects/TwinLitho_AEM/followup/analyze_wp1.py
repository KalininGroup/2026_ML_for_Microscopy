"""Read saved scores only. Post-submission, unpublished."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent/'wp1'
best=json.loads((p/'selection.json').read_text())['method']
rows=list(csv.DictReader(open(p/'scores.csv')))
summary=list(csv.DictReader(open(p/'summary.csv')))
assert len(rows)==9776 and len(summary)==376
decision=[]
for s in ('held-out','bowties','fresh'):
    a={r['layout']:r for r in rows if r['split']==s and r['method']=='Selected U-Net'}
    b={r['layout']:r for r in rows if r['split']==s and r['method']==best}
    assert a.keys()==b.keys()
    def vals(data,key):return np.array([float(data[k][key]) for k in sorted(a)])
    err=np.max(abs(vals(a,'mean_dose')-vals(b,'mean_dose')))
    assert err<1e-6
    u=vals(a,'IoU');q=vals(b,'IoU');d=u-q
    wins=int((d>0).sum())
    result='descriptive' if s=='bowties' else 'supported' if d.mean()>=.05 and wins/len(a)>=.75 else 'refuted' if d.mean()<=.02 else 'not resolved'
    test=wilcoxon(d,alternative='two-sided',zero_method='wilcox',method='auto') if s=='fresh' else None
    r=dict(status='post-submission, unpublished',split=s,physics=best,n=len(a),net=u.mean(),matched=q.mean(),delta=d.mean(),wins=wins,win_rate=wins/len(a),ties=int((d==0).sum()),max_dose_error=err,decision=result,W=test.statistic if test else '',p=test.pvalue if test else '')
    decision.append(r);print(r)
with open(p/'decisions.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=decision[0]);w.writeheader();w.writerows(decision)
fig,axs=plt.subplots(2,2,figsize=(11,8),sharey=True,sharex=True)
for ax,s in zip(axs.flat,['validation','held-out','bowties','fresh']):
    part=[r for r in summary if r['split']==s]
    def points(fn):
        t=sorted((float(r['mean_dose']),float(r['IoU'])) for r in part if fn(r['method']))
        return np.array(t).T
    for steps,color in [(35,'#4063a1'),(200,'#00766d')]:
        for pen,style in [('0.008','-'),('0','--')]:
            ax.plot(*points(lambda m:m.startswith('Sweep') and m.endswith(f'N{steps} P{pen}')),style,marker='.',color=color,label=f'{steps} steps, penalty {pen}')
    ax.scatter(*points(lambda m:m.startswith('Net ') or m=='Selected U-Net'),s=17,c='#c78010',alpha=.5,label='64 U-Net settings')
    ax.scatter(*points(lambda m:m.startswith('Matched')),c='#567483',s=25,marker='+',label='Matched grid')
    ax.scatter(*points(lambda m:m==best),s=70,facecolors='none',edgecolors='#152335',label='Selected physics')
    ax.scatter(*points(lambda m:m=='Selected U-Net'),s=85,c='#ac2650',marker='*',label='Selected U-Net',zorder=8)
    ax.set(title=s.capitalize(),ylim=(0,1));ax.grid(alpha=.15)
fig.subplots_adjust(top=.85,bottom=.22,hspace=.3)
fig.suptitle('WP1   /   Nominal pattern fidelity at different dose budgets',fontsize=16)
fig.text(.5,.91,'Post-submission · unpublished     |     '+best,ha='center')
fig.text(.5,.15,'Mean normalized dose',ha='center');fig.text(.04,.54,'Mean IoU',rotation=90)
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=9)
fig.savefig(p/'iou_vs_dose.png',dpi=180)
