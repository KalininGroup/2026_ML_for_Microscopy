import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
W=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(W+f).astype(np.float32))
nb7=t('eds_Nb_700um_1000px.tif'); cu7=t('eds_Cu_700um_1000px.tif'); se7=t('se_700um_1000px.tif')
nb6=t('eds_Nb_60um_1000px.tif'); cu6=t('eds_Cu_60um_1000px.tif')
px7,py7=0.7,0.6744
# core mask & subelement lattice in overview
core=ndi.binary_fill_holes(ndi.gaussian_filter(nb7,3)>0.15)
lab,n=ndi.label(core); core=lab==np.argmax(np.bincount(lab.ravel())[1:])+1
yy,xx=np.nonzero(core); cy,cx=yy.mean(),xx.mean(); R=np.sqrt(core.sum()/np.pi)
print('core center px',cy,cx,'core diameter um',2*R*px7)
wire=ndi.binary_fill_holes(ndi.gaussian_filter(cu7+nb7,3)>0.2); lab,n=ndi.label(wire); wire=lab==np.argmax(np.bincount(lab.ravel())[1:])+1
print('wire diameter um',2*np.sqrt(wire.sum()/np.pi)*px7)
# template: 60um Nb (and Cu) degraded to overview pixel grid
def coarse(a): return cv2.resize(ndi.gaussian_filter(a,4),(int(round(60/px7)),int(round(60/py7))),interpolation=cv2.INTER_AREA)
T=coarse(nb6)-coarse(cu6); I=ndi.gaussian_filter(nb7,0.5)-ndi.gaussian_filter(cu7,0.5)
best=[]
for ang in np.arange(-30,31,2):
    Mr=cv2.getRotationMatrix2D((T.shape[1]/2,T.shape[0]/2),ang,1.0); Tr=cv2.warpAffine(T,Mr,T.shape[::-1],borderMode=cv2.BORDER_REFLECT)
    for s in [0.9,0.95,1.0,1.05,1.1]:
        Ts=cv2.resize(Tr,None,fx=s,fy=s)
        m=cv2.matchTemplate(I,Ts,cv2.TM_CCOEFF_NORMED)
        # restrict template centre to core
        h,w=Ts.shape; cm=core[h//2:h//2+m.shape[0],w//2:w//2+m.shape[1]]; m=np.where(cm,m,-1)
        _,c,_,loc=cv2.minMaxLoc(m); best.append((c,ang,s,loc,m))
best.sort(key=lambda b:-b[0]); c,ang,s,loc,m=best[0]
print('best r',round(c,3),'angle',ang,'scale',s,'UL px (col,row)',loc)
# uniqueness: other local maxima at least 15 px away
mx=ndi.maximum_filter(m,size=15); pk=np.argwhere((m==mx)&(m>0)); vals=sorted([m[tuple(p)] for p in pk],reverse=True)[:6]
print('top peaks',np.round(vals,3))
nom=(340,754)
print('distance best vs nominal (um)',np.hypot((loc[0]-nom[0])*px7,(loc[1]-nom[1])*py7))
print('r at nominal location (angle0,s1)', [b for b in best if b[1]==0 and b[2]==1.0][0][4][nom[1],nom[0]] if True else '')
np.save('wire_loc_peaks.npy',np.array(sorted([m[tuple(p)] for p in pk],reverse=True)[:60]))   # 60 strongest matches, for wire_ms_fig.py
np.savez('wire_ms_loc.npz',core=core,cy=cy,cx=cx,loc=np.array(loc),ang=ang,s=s,score=m,peaks=np.array(vals))
