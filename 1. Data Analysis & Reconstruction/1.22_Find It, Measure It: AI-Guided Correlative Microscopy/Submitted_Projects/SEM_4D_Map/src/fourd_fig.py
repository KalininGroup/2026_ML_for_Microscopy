import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':17})
M=json.load(open('fourd_metrics.json'))
def surf(ax,Hn,cols,px,title,zlab=True,step=5,zasp=0.3):
    Hn=np.nan_to_num(Hn,nan=float(np.nanmedian(Hn))); Z=Hn[::step,::step]; C=cols[::step,::step]; y,x=np.mgrid[:Z.shape[0],:Z.shape[1]]*step*px
    sh=LightSource(315,45).hillshade(Z,vert_exag=2)[...,None]; ax.plot_surface(x,y,Z,facecolors=np.clip(C*(0.6+0.5*sh),0,1),rstride=1,cstride=1,linewidth=0,antialiased=False,shade=False)
    ax.set_box_aspect((1,Z.shape[0]/Z.shape[1],zasp)); ax.view_init(40,-60); ax.set_title(title,fontsize=17); ax.set_xticks([]); ax.set_yticks([])
    ax.set_zlabel('nm',labelpad=6); ax.zaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3)); ax.tick_params(labelsize=12)
def blend(P,conf,c1,c0):
    c1=np.array(c1); c0=np.array(c0); rgb=np.where((P>0.5)[...,None],c1,c0); a=np.where(conf,1.0,0.25)[...,None]; return a*rgb+(1-a)*np.array([0.93,0.93,0.93])
fig=plt.figure(figsize=(21,19))
# wire
w=np.load('fourd_wire.npz'); px=0.06
ax=fig.add_subplot(3,3,1); se=np.load('dl_wire.npz')['X'][0]; ax.imshow(se,cmap='gray',vmin=np.percentile(se,1),vmax=np.percentile(se,99)); ax.set_title('Wire · input: one SE image',fontsize=17); ax.axis('off')
ax=fig.add_subplot(3,3,2,projection='3d'); H=ndi.gaussian_filter(w['H'],2); surf(ax,H-H.min(),blend(w['P'],w['conf'],(0.25,0.5,0.8),(0.95,0.6,0.3)),px,'SEM-only 4D: blue Nb, orange Cu, grey unsure',zasp=0.18)
ax=fig.add_subplot(3,3,3); t=w['truth'].astype(float); t[w['ign']]=0.5; ax.imshow(t,cmap='coolwarm_r',vmin=0,vmax=1); ax.contour(w['va'].astype(float),[0.5],colors='k',linewidths=2); ax.axis('off')
m=M['wire']; ax.set_title(f"Check vs EDS: F1 {m['material_F1']:.2f}\nheight vs AFM (black box): r {m['height_r_vs_AFM']:.2f}",fontsize=17)
# polymer
p=np.load('fourd_polymer.npz'); px=0.04; S=np.load('poly_maps.npz')['S']
ax=fig.add_subplot(3,3,4); ax.imshow(S,cmap='gray',vmin=np.percentile(S,1),vmax=np.percentile(S,99)); ax.set_title('Polymer · input: one BSD scan',fontsize=17); ax.axis('off')
ax=fig.add_subplot(3,3,5,projection='3d'); H=ndi.gaussian_filter(np.nan_to_num(p['H'],nan=float(np.nanmedian(p['H']))),1); lo,hi=np.percentile(H,[0.5,99.5]); H=np.clip(H,lo,hi)
surf(ax,H-lo,blend(p['P'],p['conf'],(0.46,0.42,0.69),(0.78,0.91,0.75)),px,'SEM-only 4D: purple soft, green stiff, grey unsure')
ax=fig.add_subplot(3,3,6); tr=np.where(p['va'],p['truth'].astype(float),np.nan); ax.imshow(np.where(p['va'],tr,0.5),cmap='PRGn_r',vmin=-0.3,vmax=1.3); ax.contour(p['va'].astype(float),[0.5],colors='k',linewidths=2); ax.axis('off')
m=M['polymer']; ax.set_title(f"Check vs FIRE (black box): F1 {m['material_F1']:.2f}\nheight vs AFM: r {m['height_r_vs_AFM']:.2f} (no training at all)",fontsize=17)
# brass
b=np.load('fourd_brass.npz'); px=0.02787
from glob import glob; import tifffile
S=sum(tifffile.imread(glob(f'datasets/**/data/Brass/SEM_BSD_AFM/bsd_{q}.tif',recursive=True)[0]) for q in ['NW','NE','SW','SE'])
ax=fig.add_subplot(3,3,7); S=np.nan_to_num(S,nan=np.nanmedian(S)); ax.imshow(S,cmap='gray',vmin=np.percentile(S,1),vmax=np.percentile(S,99)); ax.set_title('Brass · input: one BSD scan',fontsize=17); ax.axis('off')
ax=fig.add_subplot(3,3,8,projection='3d'); H=np.nan_to_num(b['H'],nan=float(np.nanmedian(b['H']))); lo,hi=np.percentile(H,[0.5,99.5]); H=np.clip(H,lo,hi)
surf(ax,H-lo,np.ones(H.shape+(3,))*np.array([0.72,0.72,0.78]),px,'SEM-only 4D: height only\nmaterial: "EDS needed" (physics says invisible)')
ax=fig.add_subplot(3,3,9); ax.imshow(b['phase'],cmap='coolwarm',alpha=0.9); ax.contour(b['va'].astype(float),[0.5],colors='k',linewidths=2); ax.axis('off')
m=M['brass']; ax.set_title(f"EDS phases (BSE cannot see them)\nheight vs AFM (black outline): r {m['height_r_vs_AFM']:.2f}",fontsize=17)
plt.tight_layout(); plt.savefig('sem_only_4d.png',dpi=70)
