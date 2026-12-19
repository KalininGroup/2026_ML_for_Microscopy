"""Rebuild the figure in the README from the archived tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
ink='#112f43';accent='#04726d';orange='#b34325';ivory='#f7f6f0'
fig=plt.figure(figsize=(11,4.62),facecolor=ivory)
def text(x,y,s,size=11,weight='normal',color=ink,**kw):
    fig.text(x,y,s,fontsize=size,weight=weight,color=color,**kw)
arr=rows(root/'benchmark/screen/pilot-run/overall.csv')
text(.04,.91,'TRAVEL LIMITS     /     SEM-FASTGYM     /     512 MATCHED STARTS',10,'bold',accent)
text(.04,.815,'What happens after a blocked move?',22,'bold')
text(.04,.73,'Hard travel limit   ·   64 starts on each of eight known fields   ·   maximum 50 images per start',11)
ax=fig.add_axes([.221,.275,.731,.383])
ax.set_xlim(0,512);ax.set_ylim(-.45,2.45);ax.axis('off')
for i,(name,desc)in enumerate([('actor','No guard'),('retry','Retry once'),('reverse','Reverse now')]):
    r=next(k for k in arr if k['method']==name and k['condition']=='clamp')
    ax.text(-8,2-i,desc,ha='right',va='center',color=ink,weight='bold',size=12)
    start=0
    for key,col,fg in [('correct',accent,'white'),('wrong',orange,'white'),('timeout','#d2dfe1',ink)]:
        cnt=int(r[key])
        ax.barh(2-i,cnt,left=start,color=col,height=.75)
        ax.text(start+cnt/2,2-i,str(cnt),va='center',ha='center',weight='bold',size=11,color=fg)
        start+=cnt
    assert start==512
for x,label,col in [(.22,'Correct',accent),(.42,'Wrong stop',orange),(.64,'Timeout','#d2dfe1')]:
    text(x,.191,'■',15,'bold',col)
    text(x+.025,.194,label,11,'bold')
text(.042,.083,'With the simulator’s default margin, all three rules reached 429 correct stops. No start changed outcome.',11,'bold')
text(.042,.024,'Zhang et al., SEM-FASTGym V1.0   /   Recorded simulation   /   The policy had seen all eight fields during training.',8.8)
fig.savefig(root/'docs/overview.png',dpi=145)
