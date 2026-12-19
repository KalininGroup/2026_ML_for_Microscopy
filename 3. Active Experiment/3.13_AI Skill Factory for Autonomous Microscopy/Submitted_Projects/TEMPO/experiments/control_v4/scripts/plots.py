"""Descriptive plots, kept in native units per task."""
import csv,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('../control-cache/mpl').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
rows=list(csv.DictReader(open('results/per_seed_results.csv')))
colors=['#45607a','#007e75']
titles=['Eucentric height','C2 aperture','Autofocus']
units=['µm','aperture metric','nm']
def get(key,col='abs_residual'):
    return np.array([float(x[col]) if col!='clean' else float(x[col]=='True') for x in rows if x['session']==key])
def canv(title,subtitle):
    fig,axs=plt.subplots(1,3,figsize=(12,4.6),layout=None)
    fig.subplots_adjust(left=.07,right=.98,bottom=.18,top=.73,wspace=.38)
    fig.text(.05,.90,title,fontsize=17,weight='bold',color='#15344d')
    fig.text(.05,.82,subtitle,color='#425b74',fontsize=10)
    for j,ax in enumerate(axs):
        ax.set_title(titles[j],fontsize=11,fontweight='bold',loc='left')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#e8eef3')
        ax.set_axisbelow(True)
    return fig,axs
def save(fig,name):
    fig.savefig('figures/'+name+'.png',dpi=155)
    plt.close(fig)
for name,col,title,unit in [('accuracy_comparison','abs_residual','Mean absolute residual',None),('runtime_comparison','seconds','Mean runtime per trial','seconds'),('acquisition_tradeoff','acquisitions','Mean camera calls per trial','camera calls')]:
    fig,axs=canv(title,'Locked development comparison   /   20 trials per arm, seeds 41–60   /   lower is better')
    for j,k in enumerate('haf'):
        v=[get('reg_'+k+str(i),col).mean() for i in range(2)]
        ax=axs[j]
        bars=ax.bar(['Original','Challenger'],v,color=colors,width=.56)
        ax.bar_label(bars,fmt='%.4g',padding=4)
        ax.set_ylim(0,max(v)*1.25)
        ax.set_ylabel(unit or units[j])
    save(fig,name)
fig,axs=canv('Residuals by development seed','Independent sessions with the same seed order   /   linear scales in each task’s units')
for j,k in enumerate('haf'):
    for i,label in enumerate(['Original','Challenger']):
        axs[j].plot(range(41,61),get('reg_'+k+str(i)),color=colors[i],marker=['o','s'][i],ms=4,lw=1,label=label)
    axs[j].set_xticks([41,45,50,55,60]);axs[j].set_ylabel(units[j]);axs[j].set_xlabel('Development seed')
axs[2].legend(fontsize=8)
save(fig,'residual_distribution')
data=__import__('json').load(open('results/contrast_probe.json'))
fig,ax=plt.subplots(figsize=(8,4.8))
for i,t in enumerate([.004,.006]):
    x=[r['defocus_um'] for r in data if r['tilt_rad']==t]
    y=[r['q'] for r in data if r['tilt_rad']==t]
    ax.scatter(np.array(x)+(.22 if i else -.22),y,label=f'±{t*1000:g} mrad',color=colors[i],s=45,alpha=.7)
ax.axhline(12,color='#bf5524',ls='--',label='Confidence gate')
ax.set_yscale('log');ax.set_xticks([-8,0,8]);ax.legend(loc='lower right')
ax.set(xlabel='Commanded defocus (µm)',ylabel='Peak / background score (log scale)')
ax.set_title('Near-boundary parallax at fixed stage Z',loc='left',weight='bold')
fig.tight_layout()
save(fig,'failure_analysis')
