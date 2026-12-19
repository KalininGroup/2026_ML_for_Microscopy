import sys; sys.path.insert(0,"c1p22")
from common import *
from skimage.feature import match_template
from skimage.transform import rescale, resize
from scipy.ndimage import gaussian_filter
D="Superconducting_Wire/**/AFM_SEM_EDS/"
nb=gaussian_filter(load(D+"eds_Nb_60um_1000px.tif")[0],2)[::2,::2]; lab=np.load("c1p22/wire_clusters.npy")[::2,::2]
se=load(D+"se_60um_4000px.tif")[0]; se=se.reshape(500,8,500,8).mean((1,3))
a20=load(D+"afm_topography_retrace_20um_500px.tif")[0]; ph=load(D+"afm_phase_retrace_20um_500px.tif")[0]
a=gaussian_filter(a20-gaussian_filter(a20,80),2)
best=(-1,)
for s in np.arange(0.30,0.40,0.005):
    t=rescale(a,s,anti_aliasing=True); r=match_template(nb,t[6:-6,6:-6])
    if r.max()>best[0]: best=(r.max(),s,np.unravel_index(r.argmax(),r.shape))
v,s,(oy,ox)=best; n=int(round(500*s)); print("AFM20 fits the 60 um field at scale %.3f (%.1f um wide), NCC %.3f, offset (%d,%d) px = (%.1f, %.1f) um from field origin; nominal sidecar offset would be (%.1f, %.1f) um" % (s,s*60,v,ox+6,oy+6,(ox+6)*0.12,(oy+6)*0.12,24.19,37.08))
sl=(slice(oy+6,oy+6+n-12),slice(ox+6,ox+6+n-12))
T=resize(a20-gaussian_filter(a20,80),(n,n),anti_aliasing=True)[6:-6,6:-6]; P=resize(ph,(n,n),anti_aliasing=True)[6:-6,6:-6]
L=lab[sl]; N=nb[sl]; S=se[sl]; px_um=0.12
print("footprint px", T.shape, "um", T.shape[0]*px_um)
print("corr(topography, Nb EDS) = %.3f ; corr(phase, Nb EDS) = %.3f ; corr(SE hp, topography) = %.3f" % (np.corrcoef(T.ravel(),N.ravel())[0,1],np.corrcoef(P.ravel(),N.ravel())[0,1],np.corrcoef(hpn(S,30).ravel(),T.ravel())[0,1]))
for c,name in ((0,"Nb-rich bundle"),(1,"Cu matrix"),(2,"Ta-bearing")):
    q=L==c
    if q.sum()>50: print("  %-15s area %4.1f%%  height %.1f +- %.1f nm  phase %.3f rad" % (name,100*q.mean(),1000*T[q].mean(),1000*T[q].std(),P[q].mean()))
# step Nb-bundle minus Cu matrix, and its uncertainty by block bootstrap
q0,q1=(L==0),(L==1); dh=T[q0].mean()-T[q1].mean(); bs=[]
rng=np.random.default_rng(0); idx=np.arange(0,T.shape[0]-20,20)
for _ in range(300):
    ys=rng.choice(idx,len(idx)); xs=rng.choice(idx,len(idx)); m=np.zeros_like(q0)
    for y_,x_ in zip(ys,xs): m[y_:y_+20,x_:x_+20]=True
    if (m&q0).sum()>100 and (m&q1).sum()>100: bs.append(T[m&q0].mean()-T[m&q1].mean())
print("height step Nb-rich minus Cu: %.1f nm  (block-bootstrap 95%%: %.1f to %.1f nm)" % (1000*dh,*(1000*np.percentile(bs,[2.5,97.5]))))
