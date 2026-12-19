import numpy as np, tifffile, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
exec(open(__import__('os').path.join(__import__('os').path.dirname(__file__),'step10_3d.py')).read().split('# ---- brass')[0])
import glob; DB=glob.glob('datasets/**/data/Brass/SEM_BSD_AFM/',recursive=True)[0]
DP=glob.glob('datasets/**/data/Polymer/fine_area/SEM_BSD_AFM/',recursive=True)[0]
B=np.load('brass_maps.npz')
fig=plt.figure(figsize=(22,10))
for k,(n,afm,sfs,PX,clip) in enumerate([('Brass',B['afm'],tifffile.imread(DB+'height_shape_from_shading_processed.tif').astype(float),0.02787,[0.5,99.5]),
                                ('Polymer',np.load('poly_afm_clean_on_bsd.npy').astype(float),tifffile.imread(DP+'bsd_height_shape_from_shading.tif').astype(float),0.04,[0.05,99.95])]):
    Z,g,va,est=plane_fit_merge(afm,sfs,PX); lo,hi=np.nanpercentile(Z,clip); Z=np.clip(Z,lo,hi)-lo
    s=4; Zs=Z[::s,::s]*1000; V=va[::s,::s]; y,x=np.mgrid[:Zs.shape[0],:Zs.shape[1]]*s*PX
    base=np.where(V[...,None],np.array([0.13,0.44,0.71]),np.array([0.99,0.55,0.24]))
    sh=LightSource(315,45).hillshade(Zs,vert_exag=3)[...,None]; col=np.clip(base*(0.55+0.6*sh),0,1)
    a=fig.add_subplot(1,2,k+1,projection='3d'); a.plot_surface(x,y,Zs,facecolors=col,rstride=1,cstride=1,linewidth=0,antialiased=False,shade=False)
    a.set_box_aspect((1,Zs.shape[0]/Zs.shape[1],0.3)); a.view_init(38,-60); a.set_xlabel('x (µm)',labelpad=14); a.set_ylabel('y (µm)',labelpad=14); a.set_zlabel('height (nm)',labelpad=12)
    from matplotlib.ticker import MaxNLocator; a.zaxis.set_major_locator(MaxNLocator(4)); a.set_title(f'{n}: blue = AFM measured, orange = SEM-only estimate',fontsize=22)
plt.tight_layout(); plt.savefig('3d_snapshot.png',dpi=90)
