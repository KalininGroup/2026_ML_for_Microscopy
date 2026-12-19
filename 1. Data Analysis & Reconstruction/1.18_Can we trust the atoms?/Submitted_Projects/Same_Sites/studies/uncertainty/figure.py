"""Visual comparison of fitted-reference error and the prespecified coverage band."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
root=Path(__file__).parent
a=json.loads((root/'results/unet.json').read_bytes())['all']['methods']
b=json.loads((root/'transfer/summary.json').read_bytes())
groups=['sm_0','sm_7','sm_10','sm_13','sm_20']
labs=['Sm 0%','Sm 7%','Sm 10%','Sm 13%','Sm 20%','SrTiO₃ A','SrTiO₃ B']
def vals(model,key):
    return np.array([a[model]['groups'][g][key] for g in groups]+[b[n+'_unet']['methods'][model][key]for n in 'AB'])
ink='#142f38';bg='#faf9f4';blue='#007b75';red='#b23f34'
fig,axes=plt.subplots(1,2,figsize=(11,5.6))
fig.patch.set_facecolor(bg)
fig.subplots_adjust(left=.116,right=.958,top=.75,bottom=.21,wspace=.31)
fig.text(.032,.917,'A good average hid a failure on a new material',color=ink,fontsize=20,fontweight='bold')
fig.text(.033,.85,'U-Net  /  Five composition holdouts and one SrTiO₃ scan stack with two reference estimates',fontsize=11,color=ink)
y=np.arange(7)
for i,ax in enumerate(axes):
    ax.set_facecolor(bg)
    ax.set_ylim(6.6,-.6)
    ax.set_yticks(y,labs if not i else ['']*7)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=ink,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#d4dddc',linewidth=.75)
    ax.axhline(4.5,ls='--',color='#a0ada9',lw=1)
ax=axes[0]
ax.set_title('Forecast MAE (pm) · lower is better',loc='left',pad=12,color=ink,fontsize=12)
x=vals('full','mae');comp=vals('centroid','mae');comp[5:]=vals('amplitude','mae')[5:]
ax.hlines(y,np.minimum(x,comp),np.maximum(x,comp),color='#b9cac8',lw=3)
ax.scatter(comp,y,facecolors=bg,edgecolors=ink,s=68,zorder=3,lw=1.6)
ax.scatter(x,y,color=blue,s=66,zorder=4)
ax.set_xticks(np.arange(0,9,2));ax.set_xlim(0,8.1)
ax=axes[1];ax.set_title('Share inside predicted radius (%)',loc='left',pad=12,color=ink,fontsize=12)
c=vals('full','coverage')*100
ax.set_xticks([60,70,80,90,100]);ax.set_xlim(53,106)
ax.axvspan(85,95,color='#d1ece3',zorder=-1);ax.axvline(90,color=blue,ls=':',lw=1.4)
for j,(xx,yy) in enumerate(zip(c,y)):
    colour=blue if 85<=xx<=95 else red
    ax.scatter(xx,yy,s=63,c=colour,zorder=3)
    ax.text(xx+1.9,yy,f'{xx:.1f}',va='center',color=colour,fontsize=10)
fig.text(.033,.095,'Filled dots show the model. Open dots show centroid disagreement on Sm-BFO and vector length on SrTiO₃.',fontsize=10,color=ink)
fig.text(.033,.045,'The band marks the 85–95% target range. A and B use separate frame averages. Their disagreement exceeded the 5 pm limit.',fontsize=9.6,color=ink)
fig.savefig(root/'Coverage.png',dpi=145)
