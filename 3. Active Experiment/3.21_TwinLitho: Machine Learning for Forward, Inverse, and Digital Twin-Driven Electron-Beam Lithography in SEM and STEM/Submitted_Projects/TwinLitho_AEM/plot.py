import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from selection import load_curve, choose
a=load_curve()
original,selected=choose(a)
fig,ax=plt.subplots(1,2,figsize=(11,4.7))
fig.subplots_adjust(top=.77,bottom=.18,wspace=.22)
fig.suptitle('Dose and pattern fidelity on 36 validation layouts',fontsize=17,weight='bold',y=.96)
fig.text(.5,.835,'64 candidate settings     /     Blue line shows the best IoU attainable within each dose budget',ha='center')
for j,(key,title) in enumerate([('nominal','Nominal process'),('random','Randomized process')]):
    p=ax[j];x=a['dose'];y=a[key];ix=x.argsort()
    p.scatter(x,y,s=17,color='#90a9bc');p.step(x[ix],np.maximum.accumulate(y[ix]),where='post',color='#126198')
    p.scatter(x[original],y[original],s=90,facecolors='none',edgecolors='#222222',label='Original')
    p.scatter(x[selected],y[selected],s=80,color='#ee6822',marker='D',label='Selected',zorder=4)
    p.set(title=title,xlabel='Mean normalized dose',ylabel='Mean IoU',ylim=(0,.95 if j==0 else .55))
    p.legend(loc='upper left',frameon=False);p.spines[['right','top']].set_visible(False)
fig.savefig('trade/curve.png',dpi=180)
fig,ax=plt.subplots(2,4,figsize=(10,5.7))
fig.subplots_adjust(left=.16,right=.99,top=.8,bottom=.08,wspace=.07,hspace=.12)
fig.suptitle('Virtual SEM   /   Recovering a blank dot pattern',fontsize=17,weight='bold',y=.96)
for j,name in enumerate(['SEM_dots','SEM_dots_adjusted']):
    r=json.load(open('trade/'+name+'.json'))
    for i,(k,h,cap) in enumerate(zip(['target','delivered_dose','exposure','developed'],['Target','Delivered dose','Exposure','Developed'],[1,4,1.3,1])):
        p=ax[j,i];p.imshow(r[k],vmin=0,vmax=cap,cmap='gray' if i in (0,3) else 'viridis',interpolation='nearest');p.axis('off')
        if not j:p.set_title(h)
    fig.text(.012,.63-.38*j,('Selected' if not j else 'Adjusted')+f'\nIoU {r["scores"][1][0]:.3f}\nPeak {np.max(r["exposure"]):.2f}',fontsize=11)
fig.text(.5,.035,'Simulated PMMA/Si   /   Seed 2026   /   40 nm field   /   Development threshold 1.0',ha='center')
fig.savefig('trade/dots.png',dpi=160)
