import h5py
import numpy as np
import matplotlib.pyplot as plt
from physics import invert

with h5py.File('runs/gate.h5') as h:
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    ax=axes[0]
    im=ax.imshow(h['current_nA'][:]*1000,cmap='magma',vmax=25)
    fig.colorbar(im,ax=ax,label='Current (pA)',extend='max',shrink=.8)
    ax.set(title='Reference and molecular sites',xlabel='x (pixels)',ylabel='y (pixels)')
    z=h['z_A'][:]
    for key,color in zip(['Au','Co','L0','L1','L2','L3'],['white','#242238','#007f81','#4582bb','#d66a16','#a93c70']):
        ax.contour(h['mask_'+key][:],levels=[.5],colors=[color if key!='Co' else 'black'])
        if key=='Au':continue
        df=h['df_'+key][:]-h['Au_Hz'][:]
        f,u=invert(df,.01,.4,2080,28520)
        for a,v in zip(axes[1:],[f,u*1000]):
            a.plot(z[:601],v[:601],label=key,color=color,lw=2)
    for a,title,unit in zip(axes[1:],['Force relative to Au','Potential relative to Au'],['pN','meV']):
        a.axhline(0,color='.55',lw=.7)
        a.set(title=title,xlabel='Relative height (Å)',ylabel=unit,xlim=(0,6))
        a.spines[['top','right']].set_visible(False)
    axes[1].legend(frameon=False,ncol=2,fontsize=8)
    plt.savefig('runs/gate.png',dpi=160)
