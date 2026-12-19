import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
OR='#e8730c'; BL='#2f5fa8'; GR='#8a8f98'; GN='#1a7f5a'
E={m:json.load(open(f'../env/env_{m}.json')) for m in ['MACE','CHGNet','EA','EA_STEM']}
sites=[('lattice Si-C3','Lattice Si\n(used for fit)',1.102,0.007),('hole edge, 2-fold','Si on a hole edge',1.167,0.013),('3-fold Si one row from a hole','Si next to a hole',1.087,0.016),('Si pair (Si-Si bonded), 3-fold','Si–Si pair',1.117,0.014)]
fig,a=plt.subplots(figsize=(11,6.6))
for i,(k,lab,d,e) in enumerate(sites):
    y=len(sites)-1-i
    a.fill_betweenx([y-0.32,y+0.32],d-2*e,d+2*e,color=OR,alpha=0.22,lw=0); a.plot([d,d],[y-0.32,y+0.32],color=OR,lw=4)
    for m,mk,c,ms,dy in [('MACE','o',BL,15,0.12),('CHGNet','s',BL,14,0.12),('EA','^',GR,16,-0.12),('EA_STEM','D',GN,17,-0.12)]:
        a.plot(E[m][k]['SiC_over_CC'],y+dy,mk,color=c,ms=ms,mec='k' if m=='EA_STEM' else c,mew=1.5,zorder=5)
a.set_yticks(range(len(sites))); a.set_yticklabels([s[1] for s in sites][::-1],fontsize=25)
a.axhline(2.5,color='0.75',lw=1.5,ls=':')
a.set_xlabel('Si–C / C–C seen from above'); a.set_xlim(0.96,1.30)
for k in ['right','top','left']: a.spines[k].set_visible(False)
a.tick_params(axis='y',length=0)
h=[plt.Line2D([],[],color=OR,lw=6,label='STEM'),(plt.Line2D([],[],ls='',marker='o',color=BL,ms=14),plt.Line2D([],[],ls='',marker='s',color=BL,ms=13)),
   plt.Line2D([],[],ls='',marker='^',color=GR,ms=15,label='Classical, original'),plt.Line2D([],[],ls='',marker='D',color=GN,mec='k',ms=15,label='Classical, STEM-tuned')]
from matplotlib.legend_handler import HandlerTuple
lb=['STEM','ML (MACE, CHGNet)','Classical, original','Classical, STEM-tuned']
a.legend(h,lb,handler_map={tuple:HandlerTuple(ndivide=None,pad=0.6)},frameon=False,fontsize=22,loc='lower center',bbox_to_anchor=(0.42,1.0),ncol=2,columnspacing=1.2,handletextpad=0.4)
plt.tight_layout(); plt.savefig('v2_refit.png',dpi=130,facecolor='white',bbox_inches='tight'); plt.close()
from PIL import Image; im=Image.open('v2_refit.png').convert('RGB'); im.save('v2_refit.png'); print(im.size)
