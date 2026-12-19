import numpy as np,matplotlib,tifffile,glob; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
exec(open('fourd_fig.py').read().split("fig=plt.figure")[0])
plt.rcParams.update({'font.size':22})
fig=plt.figure(figsize=(12,15.5))
w=np.load('fourd_wire.npz'); p=np.load('fourd_polymer.npz'); b=np.load('fourd_brass.npz')
se=np.load('dl_wire.npz')['X'][0]; Sp=np.load('poly_maps.npz')['S']
Sb=np.nan_to_num(sum(tifffile.imread(glob.glob(f'datasets/**/data/Brass/SEM_BSD_AFM/bsd_{q}.tif',recursive=True)[0]) for q in ['NW','NE','SW','SE'])); Sb[Sb==0]=np.median(Sb)
rows=[('Wire',se,'SE',lambda ax: surf(ax,(lambda H:H-H.min())(ndi.gaussian_filter(w['H'],2)),blend(w['P'],w['conf'],(0.25,0.5,0.8),(0.95,0.6,0.3)),0.06,'blue Nb · orange Cu',zasp=0.18)),
      ('Polymer',Sp,'BSD',lambda ax: (lambda H: surf(ax,H-np.percentile(H,0.5),blend(p['P'],p['conf'],(0.46,0.42,0.69),(0.78,0.91,0.75)),0.04,'purple soft · green stiff'))(np.clip(ndi.gaussian_filter(np.nan_to_num(p['H'],nan=float(np.nanmedian(p['H']))),1),*np.percentile(np.nan_to_num(p['H'],nan=float(np.nanmedian(p['H']))),[0.5,99.5])))),
      ('Brass',Sb,'BSD',lambda ax: (lambda H: surf(ax,H-H.min(),np.ones(H.shape+(3,))*np.array([0.72,0.72,0.78]),0.02787,'height only · material: EDS needed'))(np.clip(np.nan_to_num(b['H'],nan=float(np.nanmedian(b['H']))),*np.percentile(np.nan_to_num(b['H'],nan=float(np.nanmedian(b['H']))),[0.5,99.5]))))]
for i,(n,img,ch,draw) in enumerate(rows):
    ax=fig.add_subplot(3,2,2*i+1); ax.imshow(img,cmap='gray',vmin=np.percentile(img,1),vmax=np.percentile(img,99)); ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel(n,fontsize=28,fontweight='bold'); ax.set_title(f'one {ch} image',fontsize=22)
    ax=fig.add_subplot(3,2,2*i+2,projection='3d'); draw(ax)
    for t in ax.texts: pass
    ax.title.set_fontsize(21)
fig.text(0.27,0.972,'INPUT',ha='center',fontsize=28,fontweight='bold',color='#1D4E5F'); fig.text(0.73,0.972,'OUTPUT: 4D map (grey = unsure)',ha='center',fontsize=26,fontweight='bold',color='#1D4E5F')
plt.tight_layout(rect=(0,0,1,0.955)); plt.savefig('sem_only_4d_slide.png',dpi=80)
