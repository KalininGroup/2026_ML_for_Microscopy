import sys; sys.path.insert(0,"c1p22")
from common import *
from skimage.feature import match_template
from skimage.transform import rescale
from scipy.ndimage import gaussian_filter
D="Superconducting_Wire/**/AFM_SEM_EDS/"
nb=gaussian_filter(load(D+"eds_Nb_60um_1000px.tif")[0],3)[::2,::2]; cu=gaussian_filter(load(D+"eds_Cu_60um_1000px.tif")[0],3)[::2,::2]   # 500 px = 60 um -> 0.12 um/px
res={}
for nm in ("afm_topography_retrace_60um_500px","afm_topography_retrace_20um_500px"):
    a=load(D+nm+".tif")[0]; a=gaussian_filter(a-gaussian_filter(a,80),2)
    j=load(D+nm+".tif")[1]; nominal=j["scan_width_um"]/60.0
    best=None
    for s in np.arange(0.15,1.01,0.05):
        t=rescale(a,s,anti_aliasing=True); 
        if t.shape[0]>=nb.shape[0]: t=t[:nb.shape[0]-1,:nb.shape[1]-1]
        for sign in (1,-1):
            r=match_template(nb,sign*t[8:-8,8:-8]); v=r.max()
            if best is None or v>best[0]: best=(v,s,sign,np.unravel_index(r.argmax(),r.shape))
    print(nm,"nominal scale (AFM px -> 500px EDS grid): %.3f"%nominal,"best NCC %.3f at scale %.2f sign %d offset(yx) %s -> field %.1f um"%(best[0],best[1],best[2],best[3],best[1]*60.0))
