import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
C=json.load(open('si_classes.json')); D=json.load(open('si_dynamics.json')); R=json.load(open('si_sites.json'))
names=D['names']; order=D['order']; n=[sum(1 for r in R if r['cls']==c) for c in order]; lab=[names[str(c)] for c in order]
cols=['tab:blue','tab:orange','tab:green','tab:purple','0.4','tab:brown']
img=np.load('3DStack13-1-exp.npy')[0,...,0]; L=np.load('3DStack13-1-coord.npy',allow_pickle=True)[()]; k0=sorted(L)[0]
fig,ax=plt.subplots(1,3,figsize=(28,8.5))
ax[0].imshow(img,cmap='gray'); 
for c,col in zip(order,cols):
    pts=[(r['y'],r['x']) for r in R if r['f']==0 and r['cls']==c]
    if pts: P=np.array(pts); ax[0].scatter(P[:,1],P[:,0],s=120,color=col,edgecolor='w',label=names[str(c)])
ax[0].axis('off'); ax[0].set_title('a  Si classes found without labels (frame 1)'); ax[0].legend(fontsize=13,loc='lower right',framealpha=0.85)
ax[1].barh(range(len(lab))[::-1],n,color=cols); ax[1].set_yticks(range(len(lab))[::-1]); ax[1].set_yticklabels(lab,fontsize=17)
for i,v in enumerate(n): ax[1].text(v+5,len(lab)-1-i,f'{v} ({v/sum(n)*100:.0f}%)',va='center',fontsize=16)
ax[1].set_xlabel('Si sites (50 frames)'); ax[1].set_title('b  Gaussian mixture, 6 classes (BIC)'); ax[1].set_xlim(0,max(n)*1.3)
bins=np.arange(0,3.01,0.15)
for c,col in zip(order[:3],cols[:3]):
    d=np.array(D['moves'][names[str(c)]]); ax[2].hist(d,bins=bins,histtype='step',lw=3.5,color=col,density=True,label=f'{names[str(c)]} (median {np.median(d):.2f})')
ax[2].axvline(1.0,color='k',ls='--',lw=2); ax[2].text(1.03,0.75,'one lattice site',fontsize=15)
ax[2].set_xlabel('Si move between frames (C-C bond lengths)'); ax[2].set_ylabel('density'); ax[2].set_title('c  How far Si moves per frame (33 s)'); ax[2].legend(fontsize=14,frameon=False,loc='upper right')
plt.tight_layout(); plt.savefig('../figures/g22_si_classes_dynamics.png',dpi=75)
