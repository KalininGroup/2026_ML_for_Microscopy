import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
Wd=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: tifffile.imread(Wd+f).astype(np.float32)
nb=t('eds_Nb_60um_1000px.tif'); cu=t('eds_Cu_60um_1000px.tif'); se=t('se_60um_4000px.tif')
ref=ndi.gaussian_filter(nb,2)-ndi.gaussian_filter(cu,2)      # filament map, 60 um / 1000 px = 0.06 um/px
a60=t('afm_topography_retrace_60um_500px.tif'); a20=t('afm_topography_retrace_20um_500px.tif')
def norm(a): a=a-ndi.gaussian_filter(a,40); return ((a-a.mean())/a.std()).astype(np.float32)
R=norm(ref)
res=[]
for name,a in [('afm60',a60),('afm20',a20)]:
    A=norm(a)
    for field in np.arange(10,66,2.0):
        npx=int(round(field/0.06))
        if npx>1000: continue
        T=cv2.resize(A,(npx,npx),interpolation=cv2.INTER_AREA)
        if npx==1000: c=float(np.corrcoef(T.ravel(),R.ravel())[0,1]); loc=(0,0)
        else:
            m=cv2.matchTemplate(R,T,cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
            m2=cv2.matchTemplate(R,-T,cv2.TM_CCOEFF_NORMED); _,c2,_,loc2=cv2.minMaxLoc(m2)
            if c2>c: c,loc=-c2,loc2
        res.append((name,field,round(float(c),3),loc))
for name in ['afm60','afm20']:
    rr=sorted([r for r in res if r[0]==name],key=lambda x:-abs(x[2]))[:4]; print(name,rr)
