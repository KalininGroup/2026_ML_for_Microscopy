"""Generate the four evidence figures from actual run outputs."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark import OUT, reference, local
import numpy as np
from pathlib import Path

dest=Path('artifacts')
dest.mkdir(exist_ok=True)
ink,teal,orange,blue='#142b46','#007e73','#be4e24','#446cab'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':ink,'text.color':ink,'axes.titleweight':'bold','axes.titlepad':10})
rows=list(csv.DictReader(open('results/summary.csv')))
def save(fig,name):
    fig.savefig(dest/(name+'.png'),dpi=200)
    plt.close(fig)


def field(m):
    if m=='Reference':
        return local(*reference())[...,0]
    with np.load(OUT/f'clean_2026_60_{m}.npz') as d:
        return local(d['u'],d['f'])[...,0]


fig,axes=plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
for ax,m,label in zip(axes,['Reference','fast_raw','pilot'],['Full scan','Fast raster','PotentialPilot']):
    im=ax.imshow(field(m),extent=[.4,19.6,19.6,.4],cmap='magma',vmin=-80,vmax=0)
    ax.set(title=label,xlabel='x (Å)',xticks=[5,10,15],yticks=[5,10,15])
axes[0].set_ylabel('y (Å)')
fig.colorbar(im,ax=axes,label='Local energy at z = 0 (meV)',shrink=.86,extend='both')
save(fig,'maps')

fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for ax,key,title in zip(axes,['local','rmse'],['Local energy, 0–4 Å','Au-relative energy, 0–6 Å']):
    for m,label,c,mark in [('raster','Slow raster',ink,'s'),('fast_raw','Fast raster',orange,'^'),
                            ('fast_grid','Phase grid',blue,'D'),('pilot','PotentialPilot',teal,'o')]:
        data=[r for r in rows if r['method']==m and r['case']=='clean']
        ax.plot([float(r['time']) for r in data],[float(r[key]) for r in data],marker=mark,
                lw=2,color=c,label=label,ms=6)
    ax.set(title=title,xlabel='Simulated acquisition time (s)',ylabel='RMSE (meV)')
    ax.grid(axis='y',alpha=.22)
axes[0].legend(fontsize=9,ncol=2,frameon=False,loc='upper right')
save(fig,'time')

fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for i,(m,label,c) in enumerate([('raster','Slow raster',ink),('fast_grid','Phase grid',blue),('pilot','PotentialPilot',teal)]):
    data=[r for r in rows if r['method']==m and r['case']!='clean']
    axes[0].bar(np.arange(3)+.25*(i-1),[float(r['local']) for r in data],.24,color=c,label=label,
                yerr=[float(r['local_sd']) for r in data],capsize=3)
axes[0].set(xticks=range(3),xticklabels=['Noise','Noise + drift','Severe'],ylabel='Local RMSE (meV)',title='120 s cap  /  five seeds',ylim=(0,3.65))
axes[0].legend(ncol=3,frameon=False,fontsize=8,loc='upper left')
coverage=list(csv.DictReader(open('results/coverage.csv')))
axes[1].plot([.45,1],[.45,1],ls='--',color='#9da6b4')
for case,c,label in [('noise',teal,'Noise'),('drift',blue,'Noise + drift'),('severe',orange,'Severe')]:
    data=[r for r in coverage if r['case']==case]
    axes[1].plot([float(r['nominal']) for r in data],[float(r['observed']) for r in data],color=c,marker='o',label=label)
axes[1].set(title='Held-out spatial blocks and seeds',xlabel='Nominal coverage',ylabel='Observed coverage')
axes[1].legend(frameon=False,fontsize=9)
save(fig,'stress')

trace=list(csv.DictReader(open(OUT/'clean_2026_60_pilot.csv')))
fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained',width_ratios=[1,1.65])
for kind,c,label in [('coarse',blue,'Grid'),('refine',orange,'Refine'),('gold',teal,'Au')]:
    r=[t for t in trace if t['action']==kind and float(t['z_A'])==0]
    axes[0].scatter([float(t['x_A']) for t in r],[float(t['y_A']) for t in r],s=10 if kind!='gold' else 55,color=c,label=label)
axes[0].invert_yaxis()
axes[0].set(title='First layer',xlabel='x (Å)',ylabel='y (Å)',aspect='equal')
axes[0].legend(loc='center left',bbox_to_anchor=(1, .5),frameon=False,fontsize=9)
for key,c,label in [('drive_Hz',orange,'PLL readout'),('estimated_Hz',teal,'Phase estimate')]:
    axes[1].plot([float(t['t_s']) for t in trace[190:270]],[float(t[key]) for t in trace[190:270]],lw=2,color=c,label=label)
axes[1].set(title='Short dwells retain probe history',xlabel='Time (s)',ylabel='Frequency shift (Hz)')
axes[1].legend(frameon=False,loc='upper left',fontsize=9,ncol=2)
axes[1].set_ylim(-6.6,2.7)
save(fig,'trace')
