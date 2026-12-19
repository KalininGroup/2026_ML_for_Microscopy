"""Plot the prespecified within-field contrast, recomputed from counts."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
with (base/'results/summary/contrasts.csv').open(newline='') as f: rows=list(csv.DictReader(f))
navy='#142d42'; sea='#006c64'; ink='#496273'; ochre='#b75025'
fig,ax=plt.subplots(figsize=(9.35,5.75))
fig.subplots_adjust(left=.116,right=.89,top=.75,bottom=.15)
fig.text(.032,.93,'What changed when travel narrowed?',weight='bold',color=navy,fontsize=18)
fig.text(.032,.871,'Extra correct stops with one retry versus memory, in percentage points',color=ink,fontsize=12)
ax.set(xlim=(-.5,14.4),ylim=(7.55,-.55))
ax.set_yticks(range(8),['Field '+x['volume'][-2:] for x in rows]);ax.set_xticks(range(0,15,2))
ax.tick_params(length=0,pad=8,colors=navy,labelsize=11)
ax.tick_params(axis='x',colors=ink,labelsize=10)
ax.spines[:].set_visible(False)
ax.axvline(0,color='#8ba2a9',lw=1)
ax.grid(axis='x',color='#d9e3e5',lw=.8)
ax.set_axisbelow(True)
for i,r in enumerate(rows):
 a,b=[100*int(r[k])/343 for k in ('delta9','delta7')]
 ax.plot([a,b],[i,i],color='#a0b7bc',lw=2,zorder=3)
 ax.scatter([a],[i],s=75,color='white',edgecolor=ochre,lw=2,marker='D',zorder=5,label='Full (±4)' if i==0 else '')
 ax.scatter([b],[i],s=90,color=sea,marker='o',zorder=6,label='Narrow (±3)' if i==0 else '')
 ax.text(15.65,i,f'+{b-a:.2f}',color=sea,weight='bold',fontsize=11,va='center',ha='right')
ax.text(15.65,-.95,'Change',ha='right',color=navy,weight='bold',fontsize=10)
ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.025,1.005),ncol=2,fontsize=11,handletextpad=.1,columnspacing=1.3,labelcolor=navy,borderpad=0)
fig.text(.032,.025,'343 matched starts per field. Each line connects two ranges on the same recorded field.',color=ink,fontsize=10)
fig.savefig(base/'Impact.png',dpi=180,facecolor='white')
