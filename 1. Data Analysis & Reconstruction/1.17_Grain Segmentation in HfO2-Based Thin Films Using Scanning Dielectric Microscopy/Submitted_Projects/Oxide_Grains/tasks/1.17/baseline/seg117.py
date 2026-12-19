import sys,glob,time,numpy as np,tifffile
sys.path.insert(0,'/Users/fabijanpitlovic/Documents/mic-hackathon-3/data-access-a')
from park import load_park
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import regionprops
t0=time.time()
def seg(img,px_nm,sigma=1.5,min_dist=3):
    # grains = local maxima of smoothed channel; watershed on inverted image, no mask (space-filling)
    s=ndi.gaussian_filter(img,sigma)
    pk=peak_local_max(s,min_distance=min_dist,exclude_border=False)
    m=np.zeros(s.shape,int); m[tuple(pk.T)]=np.arange(1,len(pk)+1)
    lab=watershed(-s,m)
    areas=np.array([r.area for r in regionprops(lab)])*px_nm**2
    d=2*np.sqrt(areas/np.pi)
    return lab,len(areas),areas.mean(),d.mean(),np.median(d)
root='d117/repo/2026_SKKU_Hackathon/Hackathon'
print('sample pos channel polarity n_grains mean_area_nm2 mean_eqdiam_nm median_eqdiam_nm')
agg={}
for sdir in sorted(glob.glob(root+'/*/Position */SDM')):
    samp,pos=sdir.split('/')[-3],sdir.split('/')[-2].replace('Position ','P')
    fz=glob.glob(sdir+'/*Z Height*')[0]; fa=glob.glob(sdir+'/*Aux4*')[0]
    for name,f in (('topo',fz),('sdm_amp',fa)):
        a,h=load_park(f); px=h['xsize_um']*1000/h['w']
        if name=='topo':
            thumb=tifffile.imread(f).astype(float)
            c=np.corrcoef(thumb.ravel(),a.ravel())[0,1]
            if samp=='HZO' and pos=='P1': print('# topo vs embedded 8-bit preview corr = %.3f (px = %.3f nm)'%(c,px))
        a=a-ndi.gaussian_filter(a,20)  # remove slow background
        for pol,img in (('max',a),('min',-a)):
            if name=='topo' and pol=='min': continue
            lab,n,ar,dm,dmed=seg(img,px)
            print(samp,pos,name,pol,n,'%.1f'%ar,'%.2f'%dm,'%.2f'%dmed)
            agg.setdefault((samp,name,pol),[]).append((n,ar,dm))
print('--- per composition (mean over 3 positions): sample channel polarity grains/frame mean_area_nm2 mean_eqdiam_nm')
for k,v in sorted(agg.items()):
    v=np.array(v); print(*k,'%.1f'%v[:,0].mean(),'%.1f'%v[:,1].mean(),'%.2f'%v[:,2].mean())
print('wall_s %.2f'%(time.time()-t0))
