import glob,json,numpy as np,tifffile,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
er=lambda m: ndi.binary_erosion(m,iterations=4)
def sep(img,p1,p0,valid):
    a=img[er(p1)&valid]; b=img[er(p0)&valid]; return abs(np.nanmedian(a)-np.nanmedian(b))/np.nanstd(img[valid])
rows={}
# brass: phase from EDS; channels on AFM-overlap region
B=np.load('brass_maps.npz'); ph=B['phase'].astype(bool); v=B['va']
rows['Brass (Cu-Zn)']={'EDS':sep(B['zf'],ph,~ph,v),'BSD sum':sep(B['S'],ph,~ph,v),'SE':sep(B['se'],ph,~ph,v),'AFM height':sep(B['afm'],ph,~ph,v),'FIRE stiffness':np.nan}
# wire: phase from EDS
W=np.load('wire_maps.npz'); ph=W['phase'].astype(bool); v=W['va']
rows['Nb3Sn wire']={'EDS':sep(W['fnb'],ph,~ph,v),'BSD sum':np.nan,'SE':sep(W['se'],ph,~ph,v),'AFM height':sep(W['afm'],ph,~ph,v),'FIRE stiffness':np.nan}
# polymer: phase from FIRE
Pz=np.load('poly_maps.npz'); cls=Pz['cls']; v=Pz['va']; dom=np.isin(cls,[1]); mat=cls==0
P=glob.glob('datasets/**/data/Polymer/fine_area/',recursive=True)[0]
rows['PS/LDPE polymer']={'EDS':np.nan,'BSD sum':sep(Pz['S'],dom,mat,v),'SE':sep(Pz['se7'],dom,mat,v),'AFM height':sep(Pz['AFM'],dom,mat,v),'FIRE stiffness':sep(Pz['STIFF'],dom,mat,v)}
chs=['EDS','BSD sum','SE','AFM height','FIRE stiffness']
M=np.array([[rows[r][c] for c in chs] for r in rows])
print(np.round(M,2))
json.dump({r:{c:(None if np.isnan(rows[r][c]) else round(float(rows[r][c]),2)) for c in chs} for r in rows},open('cross_sample_separation.json','w'),indent=1)
fig,ax=plt.subplots(figsize=(15,6.5))
im=ax.imshow(np.nan_to_num(M,nan=-1),cmap='Blues',vmin=0,vmax=max(2.5,np.nanmax(M)))
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j,i,'n/a' if np.isnan(M[i,j]) else f'{M[i,j]:.2f}',ha='center',va='center',fontsize=22,
                color='0.5' if np.isnan(M[i,j]) else ('w' if M[i,j]>1.4 else 'k'))
ax.set_xticks(range(len(chs))); ax.set_xticklabels(chs,fontsize=20); ax.set_yticks(range(len(rows))); ax.set_yticklabels(list(rows),fontsize=20)
ax.set_title('How strongly each channel separates the two phases\n(|median difference| / std; phase from EDS, or FIRE for polymer)',fontsize=21)
cb=plt.colorbar(im,ax=ax,fraction=0.03,pad=0.02); cb.ax.tick_params(labelsize=18)
plt.tight_layout(); plt.savefig('cross_sample_channels.png',dpi=100)
