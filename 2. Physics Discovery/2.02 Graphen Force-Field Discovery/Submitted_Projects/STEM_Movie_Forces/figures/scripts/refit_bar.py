import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
BL='#2f5fa8'; GR='#a3a8b0'; GN='#1a7f5a'
E={m:json.load(open(f'../env/env_{m}.json')) for m in ['MACE','CHGNet','EA','EA_STEM']}
sites=[('lattice Si-C3','Lattice Si\n(fitted)',1.102),('hole edge, 2-fold','Si on a\nhole edge',1.167),('3-fold Si one row from a hole','Si next to\na hole',1.087)]
mods=[('ML (MACE, CHGNet)',None,BL),('Classical, original',lambda k:E['EA'][k]['SiC_over_CC'],GR),('Classical, STEM-tuned',lambda k:E['EA_STEM'][k]['SiC_over_CC'],GN)]
fig,a=plt.subplots(figsize=(11,6.2)); w=0.26
for j,(lab,f,c) in enumerate(mods):
    v=[(np.mean([abs(E[m][k]['SiC_over_CC']/d-1) for m in ['MACE','CHGNet']]) if f is None else abs(f(k)/d-1))*100 for k,_,d in sites]; x=np.arange(3)+(j-1)*w
    a.bar(x,v,w*0.92,color=c,label=lab)
    for xi,vi in zip(x,v): a.text(xi,vi+0.3,f'{vi:.1f}',ha='center',va='bottom',fontsize=21,color=c if c!=GR else '#6b7079',fontweight='bold' if c==GN else 'normal')
a.set_xticks(range(3)); a.set_xticklabels([s[1] for s in sites],fontsize=25)
a.axvline(0.5,color='0.7',lw=1.5,ls=':')
a.set_ylabel('Error vs STEM (%)'); a.set_ylim(0,17)
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=23,loc='upper left')
plt.tight_layout(); plt.savefig('v2_refit_bar.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close()
from PIL import Image; im=Image.open('v2_refit_bar.png').convert('RGB'); im.save('v2_refit_bar.png'); print(im.size)
