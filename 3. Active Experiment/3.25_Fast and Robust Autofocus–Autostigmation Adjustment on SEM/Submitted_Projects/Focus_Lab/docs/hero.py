"""Render the verified SEM results. CPython 3.12, matplotlib 3.11.2, Pillow."""
from pathlib import Path
import csv, json, os, sys, datetime, tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

HERE=Path(__file__).resolve().parent
R=HERE.parent
def load(name):return json.loads((R/name).read_bytes())
with (R/'diagnostics/Window 325/results/overall.csv').open(newline='') as h:
    wall={(r['side'],r['arm']):float(r['rate']) for r in csv.DictReader(h) if r['kind']=='wall'}
eq=load('equal_tuning/results/decision.json')
rl=load('bridge/results/comparison.json')['open']
diag=load('diagonal/results/decision.json')['25']
assert not eq['passed'] and not diag['gates']['five_points']
assert rl['actor']['n']==rl['guard']['n']==640
assert rl['guard_minus_actor']['losses']==183 and rl['guard_minus_actor']['wins']==0
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'path','svg.hashsalt':'SEM325',
                     'font.size':10,'axes.unicode_minus':True})
INK='#112D42';TEAL='#007565';OCHRE='#B24212';MUTED='#415F70';RULE='#CCDADD';PAPER='#FFFFFF'
F=plt.figure(figsize=(16,9),facecolor=PAPER)
def text(x,y,s,size=10,color=INK,w='normal',ha='left',**kw):
    return F.text(x,y,s,ha=ha,va='center',color=color,fontsize=size,weight=w,**kw)
def rule(x1,y1,x2,y2,c=RULE,lw=1):
    F.add_artist(Line2D([x1,x2],[y1,y2],transform=F.transFigure,color=c,lw=lw))
def patch(x,y,w,h,c):
    F.add_artist(Rectangle((x,y),w,h,transform=F.transFigure,facecolor=c,edgecolor='none',zorder=-1))
def num(x):return f'{x:+.2f}'.replace('-','−')
def axis(pos,xlim,xt):
    a=F.add_axes(pos,facecolor='none')
    a.set_xlim(*xlim);a.set_xticks(xt)
    a.tick_params(axis='x',labelcolor=MUTED,length=0,labelsize=9,pad=6)
    a.set_axisbelow(True);a.grid(axis='x',lw=.8,color='#DCE7E9')
    a.set_yticks([])
    for s in a.spines.values():s.set_visible(False)
    return a

rule(.035,.961,.965,.961,TEAL,2.4)
text(.035,.922,'TRAVEL LIMITS     /     SEM-FASTGYM V1.0     /     CHALLENGE 3.25',11,TEAL,'bold')
text(.965,.922,'ROHITDUTT PUJARI    ·    FAU ERLANGEN',10,MUTED,'bold','right')
text(.035,.860,'Changing the recorded boundary reversed the controller ranking',24,INK,'bold')
text(.035,.801,'An exact stop matches the expert setting on focus and both stigmators. The three experiments use different operating rules.',12,MUTED)
rule(.035,.756,.965,.756)
for x in (.356,.686):rule(x,.739,x,.241)
for x,letter,title,sub in [(.035,'A','Move one boundary','40,110 paired placements  /  cap 25'),(.377,'B','Tune both controllers','163,840 placements per arm  /  cap 25'),(.708,'C','Block an RL action','640 starts  /  cap 50  /  margin two')]:
    text(x,.710,letter,15,TEAL,'bold');text(x+.025,.710,title,14,INK,'bold')
    text(x,.668,sub,10,MUTED)
for x,c,s in [(.035,TEAL,'Learned hybrid'),(.178,INK,'Classical search')]:
    patch(x,.611,.010,.018,c);text(x+.015,.620,s,10,c,'bold')
a=axis([.124,.352,.211,.230],(0,104),[0,25,50,75,100])
a.set_ylim(-.48,2.48)
for j,(label,side,left,right) in enumerate([('Full grid','0','learn','tuned'),('Closer edge\nunknown','1','learn','tuned'),('Closer edge\nknown','1','safeH','safeTuned')]):
    y=2-j
    a.text(-4,y,label,ha='right',va='center',fontsize=10,color=INK,linespacing=1.1)
    for k,c,dy in [(left,TEAL,.142),(right,INK,-.142)]:
        v=wall[side,k]
        a.barh(y+dy,v,.225,color=c)
        a.text(v+1.6,y+dy,f'{v:.2f}',ha='left',va='center',fontsize=9.4,color=c,weight='bold')
text(.224,.286,'Exact stops (%)',10,MUTED,'bold','center')
text(.035,.245,'Known limits change both policies.',9.8,MUTED)

text(.377,.620,'Hybrid minus classical search',10,INK,'bold')
a=axis([.431,.352,.191,.230],(-5,6),[-5,-2.5,0,2.5,5])
a.set_ylim(-1.72,6.6)
a.axvline(0,color=INK,lw=1.1)
a.axvline(5,color=OCHRE,lw=1.2,ls=(0,(3,3)))
for row,(dt,r) in enumerate(sorted(eq['by_date'].items())):
    y=6-row;v=r['delta_pp'];clr=TEAL if v>0 else OCHRE
    a.plot([0,v],[y,y],color=clr,lw=1.4)
    a.plot(v,y,'o',color=clr,ms=6.5)
    stamp=datetime.date.fromisoformat(dt)
    label=f"{stamp.day} "+('Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[stamp.month-1])
    a.text(-5.3,y,label,ha='right',va='center',fontsize=9.5,color=INK)
    a.text(8.7,y,num(v),ha='right',va='center',fontsize=9.5,color=clr)
v=eq['primary']['mean'];lo,hi=eq['primary']['interval95']
a.axhline(-.53,color=RULE,lw=.8);a.plot([lo,hi],[-1.16]*2,color=INK,lw=2.5)
a.plot(v,-1.16,'D',color=INK,ms=7)
a.text(-5.3,-1.16,'Mean',ha='right',va='center',color=INK,weight='bold')
a.text(8.7,-1.16,num(v),ha='right',va='center',color=INK,weight='bold')
text(.525,.286,'Difference (percentage points)',10,MUTED,'bold','center')
text(.377,.245,'Mean with descriptive 95% interval. Dashed line at +5.',9.2,MUTED)

text(.708,.620,'Exact stops and exits',10,INK,'bold')
a=axis([.708,.405,.250,.186],(0,100),[0,25,50,75,100])
a.set_ylim(-.45,1.76)
for y,key,label,c in [(1,'actor','Pretrained RL',INK),(0,'guard','RL with clip and stop',OCHRE)]:
    z=rl[key]
    a.barh(y,z['exact_pct'],.43,color=c)
    a.text(.0,y+.455,label,color=INK,weight='bold',size=10,va='center')
    a.text(99,y+.455,f"{z['exit']} exits",ha='right',color=MUTED,size=10,va='center')
    a.text(z['exact_pct']-2,y,f"{z['hit']}/{z['n']}",color='white',ha='right',weight='bold',va='center',size=10)
text(.831,.342,'Exact stops (%)',10,MUTED,'bold','center')
text(.708,.290,'183 correct stops lost. No gains.',11.5,OCHRE,'bold')
text(.708,.245,'The pretrained actor saw all 40 volumes.',9.8,MUTED)

patch(.035,.104,.930,.102,'#EAF4F1')
text(.048,.172,'FOLLOW-UP     /     ONE JOINT PROBE',10,TEAL,'bold')
c=diag['arms']['classical'];d=diag['arms']['ranked'];gain=diag['contrasts']['classical']['mean_pp']
text(.048,.134,f"Exact stops rose from {c['exact_pct']:.2f}% to {d['exact_pct']:.2f}% with {d['requests']-c['requests']:.2f} more requests on average. The {gain:.2f}-point gain missed the five-point requirement.",11.4,INK,'bold')
text(.035,.064,'A and B use equal weights for seven acquisition dates. C uses 16 starts per volume and permits synthetic exterior frames for the original actor.',9.6,MUTED)
text(.035,.032,'Zhang et al., SEM-FASTGym V1.0  ·  doi:10.5281/zenodo.25042491  ·  CC BY 4.0  ·  Reused volumes in simulation. No independent specimen or hardware test.',9.3,MUTED)
F.savefig(HERE/'hero.svg',format='svg',metadata={'Date':None,'Title':'How SEM sampling boundaries affect exact stops'})
F.savefig(HERE/'hero.png',dpi=300)
plt.close(F)
with Image.open(HERE/'hero.png') as im:
    assert im.size==(4800,2700) and abs(im.info['dpi'][0]-300)<.1
print('Rendered 4800 x 2700 at 300 dpi and vector SVG')

