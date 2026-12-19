import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
OR='#e8730c'; BL='#2f5fa8'; GR='#8a8f98'; GN='#1a7f5a'
from PIL import Image
def save(n):
    plt.savefig(n,dpi=130,facecolor='white',bbox_inches='tight'); plt.close(); Image.open(n).convert('RGB').save(n)
# Si classes
d=json.load(open('../si_classes.json'))['classes']; names={0:'Lattice Si (3 C)',2:'Si next to Si',5:'Si on a hole edge',1:'Si pair / cluster',3:'Si at a hole',4:'Cluster, 3+ Si'}
d=sorted(d,key=lambda c:-c['n'])
fig,a=plt.subplots(figsize=(10,5.6))
cols=[BL if c['cls']==0 else GR for c in d][::-1]
y=np.arange(len(d)); a.barh(y,[c['frac']*100 for c in d][::-1],color=[OR if c['cls']==0 else GR for c in d][::-1],height=0.65)
for yi,c in zip(y,d[::-1]): a.text(c['frac']*100+0.8,yi,(f"{c['frac']*100:.0f}%" if c['frac']>=0.01 else f"{c['frac']*100:.1f}%"),va='center',fontsize=24)
a.set_yticks(y); a.set_yticklabels([names[c['cls']] for c in d][::-1],fontsize=24); a.set_xlabel('Share of Si sites, 50 frames (%)'); a.set_xlim(0,40)
for k in ['right','top','left']: a.spines[k].set_visible(False)
a.tick_params(axis='y',length=0); save('f_classes.png')
# imaging check
lab=['MACE\nstructure','Image\nsetting 1','Image\nsetting 2','Image\nsetting 3','Image\nsetting 4','STEM\ndata']; v=[-3.2,-2.3,-2.8,-9.4,-13.9,0.9]
fig,a=plt.subplots(figsize=(11,5.8)); c=[BL,GR,GR,GR,GR,OR]
a.bar(range(6),v,color=c,width=0.7); a.axhline(0,color='k',lw=1.5)
for i,x in enumerate(v): a.text(i,x+(0.4 if x>0 else -0.4),f'{x:+.1f}',ha='center',va='bottom' if x>0 else 'top',fontsize=23)
a.set_xticks(range(6)); a.set_xticklabels(lab,fontsize=21); a.set_ylabel('First-ring C–C change (%)'); a.set_ylim(-17,3.5)
for k in ['right','top']: a.spines[k].set_visible(False)
save('f_imaging.png')
