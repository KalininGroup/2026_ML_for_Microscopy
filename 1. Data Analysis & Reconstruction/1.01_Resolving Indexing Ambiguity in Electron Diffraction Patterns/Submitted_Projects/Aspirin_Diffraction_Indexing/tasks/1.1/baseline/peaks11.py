import glob,time,sys,numpy as np,tifffile
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
fs=sorted(glob.glob('d11/data/AspirinData/raw/*.tiff'))
print('n_frames',len(fs))
with tifffile.TiffFile(fs[0]) as t:
    p=t.pages[0]; print('shape',p.shape,'dtype',p.dtype,'pages',len(t.pages)); 
    for tag in p.tags.values():
        if tag.name not in('StripOffsets','StripByteCounts'): print('  tag',tag.name,str(tag.value)[:120])
CAL=0.00583  # 1/A per px from datainfo.txt
def find(a):
    a=a.astype(np.float32)
    bg=ndi.median_filter(ndi.zoom(a,0.25,order=1),size=15); bg=ndi.zoom(bg,4,order=1)[:a.shape[0],:a.shape[1]]
    d=ndi.gaussian_filter(a-bg,1.0)
    sig=1.4826*np.median(np.abs(d-np.median(d)))+1e-6
    pk=peak_local_max(d,min_distance=4,threshold_abs=6*sig,exclude_border=8)
    # centre = brightest blob of heavily smoothed frame
    c=np.unravel_index(np.argmax(ndi.gaussian_filter(a,5)),a.shape)
    r=np.hypot(pk[:,0]-c[0],pk[:,1]-c[1])
    pk=pk[r>12]; r=r[r>12]
    return pk,r,c,sig,d
t0=time.time(); N=[];C=[];R=[];mx=[]
for i,f in enumerate(fs):
    a=tifffile.imread(f)
    pk,r,c,sig,d=find(a); N.append(len(pk)); C.append(c); R.extend(r.tolist()); mx.append(int(a.max()))
    if i<5: print(f.split('/')[-1],'min',int(a.min()),'max',int(a.max()),'mean %.2f'%a.mean(),'centre',c,'spots',len(pk))
N=np.array(N);C=np.array(C);R=np.array(R)
print('spots/frame: mean %.1f median %.0f p10 %.0f p90 %.0f min %d max %d'%(N.mean(),np.median(N),np.percentile(N,10),np.percentile(N,90),N.min(),N.max()))
for th in (5,10,20,40): print('frames with >=%d spots: %d of %d'%(th,(N>=th).sum(),len(N)))
print('centre row mean %.1f sd %.1f ; col mean %.1f sd %.1f'%(C[:,0].mean(),C[:,0].std(),C[:,1].mean(),C[:,1].std()))
print('frames with saturated max (255): %d ; max of max %d'%((np.array(mx)==255).sum(),max(mx)))
g=R*CAL
print('spot |g| [1/A]: p5 %.3f median %.3f p95 %.3f max %.3f -> d-spacing at p95 %.2f A, at max %.2f A'%(np.percentile(g,5),np.median(g),np.percentile(g,95),g.max(),1/np.percentile(g,95),1/g.max()))
print('total spots',len(R),'wall_s %.1f'%(time.time()-t0))
np.save('d11/spots_per_frame.npy',N)
