import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
BL='#2f5fa8'; GN='#1a7f5a'; LG='#7cc4a4'
d=json.load(open('../dmace/dmace_results.json'))
S=[('lattice','Lattice Si'),('inner','Si next to\na hole'),('edge','Si on a\nhole edge'),('pair','Si–Si\npair')]
M=[('MACE','MACE (ML)',BL),('MACE+Delta','+ STEM correction',GN),('MACE+Delta+H','+ H on hole edges (assumed)',LG)]
fig,a=plt.subplots(figsize=(11.5,6.4)); w=0.27
for g,(k,_) in enumerate(S):
    u=2*d['STEM_sem'][k]/d['STEM'][k]*100
    a.fill_between([g-0.45,g+0.45],0,u,color='0.85',lw=0,zorder=0)
for j,(m,lab,c) in enumerate(M):
    v=[abs(d[m][k]/d['STEM'][k]-1)*100 for k,_ in S]; x=np.arange(4)+(j-1)*w
    a.bar(x,v,w*0.92,color=c,label=lab,zorder=2)
    for xi,vi in zip(x,v): a.text(xi,vi+0.3,f'{vi:.1f}',ha='center',va='bottom',fontsize=19,color='k' if j else BL,fontweight='bold' if j==2 else 'normal',zorder=3)
a.fill_between([],[],color='0.85',label='STEM uncertainty (2σ)')
a.set_xticks(range(4)); a.set_xticklabels([s[1] for s in S],fontsize=24)
a.set_ylabel('Error vs STEM (%)'); a.set_ylim(0,18.5); a.set_xlim(-0.55,3.55)
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=21,loc='upper right')
plt.tight_layout(); plt.savefig('v2_dmace.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close()
from PIL import Image; im=Image.open('v2_dmace.png').convert('RGB'); im.save('v2_dmace.png'); print(im.size)
