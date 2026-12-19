import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fam='Liberation Sans'
for f in fm.findSystemFonts():
    if 'Arial' in f or 'arial' in f: fm.fontManager.addfont(f); fam='Arial'
plt.rcParams.update({'font.family':fam,'font.size':28,'axes.linewidth':1.5,'xtick.major.width':1.5,'ytick.major.width':1.5,'xtick.major.size':7,'ytick.major.size':7})
OR='#e8730c'; GR='#8a8f98'; BL='#2f5fa8'
# --- STEM pair
E=np.load('../3DStack13-1-exp.npy')[...,0]; L=np.load('../coords_corrected.npy',allow_pickle=True)[()]
fig,ax=plt.subplots(1,2,figsize=(14,7.6))
for a,n in zip(ax,[0,49]):
    a.imshow(E[n],cmap='gray'); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
    s=L[n][L[n][:,2]==1]
    a.scatter(s[:,1],s[:,0],s=300,facecolors='none',edgecolors=OR,linewidths=3)
    a.set_xlabel(f'{n*33.5/60:.0f} min',fontsize=34)
ax[0].plot([30,30+128],[480,480],color='w',lw=8); ax[0].text(94,462,'2 nm',color='w',ha='center',fontsize=30)
plt.tight_layout(w_pad=1.5); plt.savefig('v2_stem_pair.png',dpi=130); plt.close()
# --- threshold ladder
rows=[('Edge C next to Si leaves',13.38,13.75,OR),('Si moves one site',14.0,14.5,BL),('Edge C far from Si leaves',14.88,16.75,GR),('C knocked out of the sheet',16.0,17.0,'#444444')]
fig,a=plt.subplots(figsize=(13,5.6))
for i,(lab,lo,hi,c) in enumerate(rows):
    y=len(rows)-1-i
    a.plot([lo,hi],[y,y],color=c,lw=22,solid_capstyle='round')
    a.text(12.15,y,lab,ha='right',va='center',fontsize=30,color=c if c!=GR else '#5b6068',fontweight='bold' if i==0 else 'normal')
a.set_xlim(12.3,17.6); a.set_xticks([13,14,15,16,17]); a.set_ylim(-0.7,len(rows)-0.3); a.set_yticks([])
a.set_xlabel('Energy one electron must give a C atom (eV)',fontsize=30)
for k in ['left','right','top']: a.spines[k].set_visible(False)
plt.tight_layout(); plt.savefig('v2_ladder.png',dpi=130,bbox_inches='tight'); plt.close()
# --- loss ratio
fig,a=plt.subplots(figsize=(7,5.6))
a.axhspan(1.41,1.90,color=OR,alpha=0.15,lw=0)
a.errorbar([0],[1.64],yerr=[[0.23],[0.26]],fmt='o',ms=20,color=OR,lw=4,capsize=12,capthick=4)
a.plot([1,1.25],[1.72,1.88],'D',ms=18,color=BL)
a.axhline(1,color='0.6',lw=2,ls='--')
a.set_xticks([0,1.125]); a.set_xticklabels(['STEM\nmovie','ML MD\nprediction'],fontsize=30)
a.set_xlim(-0.6,1.75); a.set_ylim(0.8,2.2); a.set_ylabel('Edge loss: next to Si\n÷ far from Si',fontsize=28)
a.text(1.75,1.02,'no Si effect',ha='right',va='bottom',fontsize=22,color='0.45')
for k in ['right','top']: a.spines[k].set_visible(False)
plt.tight_layout(); plt.savefig('v2_ratio.png',dpi=130,bbox_inches='tight'); plt.close()
# --- lattice check
m=[('MACE (ML)',1.108,BL),('CHGNet (ML)',1.096,BL),('Tersoff',1.084,GR),('xTB',1.132,GR),('Erhart-Albe',1.148,GR)]
fig,a=plt.subplots(figsize=(9,5.6))
a.axvspan(-1,1,color=BL,alpha=0.10,lw=0); a.axvline(0,color=OR,lw=4)
for i,(n,v,c) in enumerate(m):
    d=(v/1.105-1)*100; y=len(m)-1-i
    a.barh(y,d,height=0.6,color=c); a.text(max(d,0)+0.15,y,f'{d:+.1f}%'.replace('-','−'),va='center',ha='left',fontsize=26)
a.set_yticks(range(len(m))); a.set_yticklabels([x[0] for x in m][::-1],fontsize=28)
a.set_xlim(-2.4,5.6); a.set_xticks([-2,0,2,4]); a.set_xlabel('Si–C bond vs STEM (%)',fontsize=30)
a.text(0,len(m)-0.35,'STEM',color=OR,ha='center',fontsize=26,fontweight='bold')
for k in ['right','top','left']: a.spines[k].set_visible(False)
a.tick_params(axis='y',length=0)
plt.tight_layout(); plt.savefig('v2_lattice.png',dpi=130,bbox_inches='tight'); plt.close()
