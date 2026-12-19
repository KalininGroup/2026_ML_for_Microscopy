from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
root=Path(__file__).resolve().parent
with (root/'reports/summary.csv').open() as f:
    data={(r['group'],r['arm']):r for r in csv.DictReader(f) if r['cap']=='25'}
with (root/'reports/volumes.csv').open() as f:
    raw=[r for r in csv.DictReader(f) if r['cap']=='25' and r['group']=='all']
from statistics import mean
dates=sorted({r['date'] for r in raw})
def avg(d,a):return mean(float(r['exact'])*100 for r in raw if r['date']==d and r['arm']==a)
green,blue,red,navy='#00766b','#385d89','#ac4c2b','#102e36'
plt.rcParams.update({'font.size':10,'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.labelcolor':navy,'axes.titleweight':'bold','svg.fonttype':'none','font.family':'DejaVu Sans'})
fig,axes=plt.subplots(1,3,figsize=(15.4,5.25),gridspec_kw={'width_ratios':[1.06,1.1,1.04]})
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.74,wspace=.61)
fig.text(.032,.898,'Does the correction transfer to a different recording session?',fontsize=20,weight='bold')
fig.text(.033,.817,'SEM-FASTGym  /  40 regions  /  25,346 starts  /  25 requests  /  equal weight per volume',fontsize=11)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dfe3e4')
a,b,c=axes
a.set_title('A   Exact stops',loc='left',pad=12)
for i,(method,col,label) in enumerate([('learned',green,'Volume split'),('date',blue,'Date split'),('lmin_quad',red,'Classical')]):
    x=100*float(data['all',method]['exact'])
    a.barh(2-i,x,color=col,height=.5)
    a.text(x+2,2-i,f'{x:.2f}%',va='center',weight='bold')
a.set_yticks([2,1,0],['Volume split','Date split','Classical'])
a.set_xlim(0,100);a.set_xlabel('Exact stops (%)')
b.set_title('B   Sensitivity to the grid edge',loc='left',pad=12)
for i,(group,key,label) in enumerate([('all','exact','All starts'),('interior','exact','Interior starts'),('all','strict','Recorded only')]):
    x,y=[100*float(data[group,k][key]) for k in ('learned','lmin_quad')]
    b.barh(2-i,x-y,color=green,height=.5)
    b.text(x-y+.25,2-i,f'+{x-y:.2f}',va='center',weight='bold')
b.set_yticks([2,1,0],['All starts','Interior starts','Recorded only'])
b.set_xlim(0,18);b.set_xlabel('Volume split minus classical (pp)')
c.set_title('C   Differences by date',loc='left',pad=12)
for i,date in enumerate(dates):
    z=avg(date,'learned')-avg(date,'lmin_quad')
    c.barh(6-i,z,color=green if z>=0 else red,height=.61)
    c.text(z+1 if z>=0 else z-1,6-i,f'{z:+.1f}',va='center',ha='left' if z>=0 else 'right',fontsize=9)
c.set_yticks(range(6,-1,-1),[d[5:] for d in dates])
c.axvline(0,color=navy,linewidth=.7)
c.set_xlim(-19,61);c.set_xlabel('Volume split minus classical (pp)')
fig.text(.033,.079,'Recorded only counts any path that used a simulated frame as a failure. Panel C groups the five-fold predictions by acquisition date.',fontsize=10)
fig.text(.033,.035,'The date split in panel A retrains on all other dates. Dates do not establish specimen identity. Data from Zhang et al., SEM-FASTGym V1.0, CC BY 4.0.',fontsize=9)
for ext in ('svg','png'):fig.savefig(root/('Transfer.'+ext),dpi=300)

