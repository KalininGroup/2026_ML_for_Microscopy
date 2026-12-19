import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':26})
E=np.load('../3DStack13-1-exp.npy')[...,0]
L=np.load('../coords_corrected.npy',allow_pickle=True)[()]
print(np.unique(L[0][:,2],return_counts=True))
fig,ax=plt.subplots(1,2,figsize=(14,7.4))
for a,n in zip(ax,[0,49]):
    a.imshow(E[n],cmap='gray'); a.set_xticks([]); a.set_yticks([])
    c=L[n]; s=c[c[:,2]==1]
    a.scatter(s[:,1],s[:,0],s=260,facecolors='none',edgecolors='#ff8c1a',linewidths=2.5)
    a.set_xlabel(f'frame {n+1}   (t = {n*33.5/60:.0f} min)')
plt.tight_layout(); plt.savefig('stem_pair.png',dpi=130)
