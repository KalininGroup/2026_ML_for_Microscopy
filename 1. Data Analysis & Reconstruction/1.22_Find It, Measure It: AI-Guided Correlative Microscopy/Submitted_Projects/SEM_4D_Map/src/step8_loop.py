"""Predict-measure-update loop: start from SEM-only prediction, 'measure' small slow-channel patches
(FIRE for polymer, AFM for brass) where the map is most uncertain, refit, repeat. Compare with random patch placement."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import LogisticRegression
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
rng0=np.random.default_rng(0)
def f1(p,t,m): p=p[m]; t=t[m]; tp=(p&t).sum(); return 2*tp/max(2*tp+(p&~t).sum()+(~p&t).sum(),1)
def patches(mask,n):  # grid of n x n patches fully inside mask
    H,W=mask.shape; out=[]
    for y in range(0,H-n+1,n):
        for x in range(0,W-n+1,n):
            if mask[y:y+n,x:x+n].mean()>0.95: out.append((y,x))
    return out

# ======================= POLYMER: BSD/SE -> soft-domain map (truth = FIRE) =======================
d=np.load('dl_polymer.npz'); X=d['X']; y=d['y'].astype(bool); ign=d['ignore'].astype(bool); valid=d['valid'].astype(bool)
S=X[0]+X[1]+X[2]+X[3]; se=X[4]
z=lambda a: (a-np.median(a[valid]))/(1.4826*np.median(np.abs(a-np.median(a[valid]))))
Sg=ndi.gaussian_filter(z(S),1.5); SEg=ndi.gaussian_filter(z(se),1.0)
shadow=ndi.binary_dilation((ndi.gaussian_filter(z(S),1.0)>3)|(np.abs(SEg)>4.5),iterations=8)
F=np.stack([Sg,ndi.gaussian_filter(z(S),4),SEg,shadow.astype(float)],-1)   # simple per-pixel features
evalm=valid&~ign
PXp=0.04; npat=int(round(2.0/PXp))                                         # 2x2 um FIRE patches
cand=patches(valid,npat)
def poly_predict(meas):
    """meas: boolean map of pixels already measured by FIRE. Returns P(soft)."""
    if meas.sum()<50 or y[meas].sum()<5 or (~y[meas]).sum()<5:
        # SEM-only physics prior: LDPE predicted ~7% darker in BSD -> unsupervised 2-cluster split of BSD darkness
        g=GaussianMixture(2,random_state=0).fit(Sg[valid&~shadow].reshape(-1,1)); dark=np.argmin(g.means_.ravel())
        p=g.predict_proba(Sg.reshape(-1,1))[:,dark].reshape(Sg.shape); p[shadow]=0.05
    else:
        Xm=F[meas]; lr=LogisticRegression(class_weight='balanced',max_iter=500).fit(Xm,y[meas])
        p=lr.predict_proba(F.reshape(-1,F.shape[-1]))[:,1].reshape(Sg.shape)
    p=np.where(meas,y.astype(float),p)          # measured pixels are known
    return p
def run_poly(strategy,K=30,seed=0):
    rng=np.random.default_rng(seed); meas=np.zeros_like(y); done=set(); scores=[]
    for k in range(K+1):
        p=poly_predict(meas)
        # threshold chosen without truth: 0.5 on calibrated/learned prob
        scores.append(f1(p>=0.5,y,evalm))
        if k==K: break
        unc=1-2*np.abs(p-0.5)                      # 1 = maximally unsure
        left=[c for c in cand if c not in done]
        if strategy=='uncertainty':
            c=max(left,key=lambda c: unc[c[0]:c[0]+npat,c[1]:c[1]+npat].mean())
        else: c=left[rng.integers(len(left))]
        done.add(c); meas[c[0]:c[0]+npat,c[1]:c[1]+npat]=True
    return np.array(scores)
Kp=30
pa=run_poly('uncertainty',Kp); pr=np.mean([run_poly('random',Kp,s) for s in range(10)],0)
frac_p=npat**2/valid.sum()
print('polymer F1 start',round(pa[0],3),' after 10: active',round(pa[10],3),'random',round(pr[10],3),' after 30: active',round(pa[30],3),'random',round(pr[30],3))

# ======================= BRASS: BSD -> height map (truth = AFM) =======================
d=np.load('dl_brass_v3.npz'); SFS=hp_=None; Xb=d['X']; hb=d['y']; vb=d['valid'].astype(bool); PX=float(d['px_um'])
hbf=np.where(vb,hb,np.median(hb[vb]))
hp=lambda a,s1=1,s2=25: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)
NW,NE,SW,SE_=Xb[0],Xb[1],Xb[2],Xb[3]; Sb=NW+NE+SW+SE_
GX=hp((NE+SE_-NW-SW)/Sb,2,25); GY=hp((NW+NE-SW-SE_)/Sb,2,25)
gyA,gxA=np.gradient(ndi.gaussian_filter(hbf,2),PX); TX=hp(gxA,2,25); TY=hp(gyA,2,25)
def frankot(p,q):
    H,W=p.shape; wx=np.fft.fftfreq(W)*2*np.pi; wy=np.fft.fftfreq(H)*2*np.pi; WX,WY=np.meshgrid(wx,wy); den=WX**2+WY**2; den[0,0]=1
    Zf=(-1j*WX*np.fft.fft2(p)-1j*WY*np.fft.fft2(q))/den; Zf[0,0]=0; return np.real(np.fft.ifft2(Zf))*PX
target=hp(hbf); em=ndi.binary_erosion(vb,iterations=25)
bpat=int(round(3.0/PX)); bcand=patches(ndi.binary_erosion(vb,iterations=10),bpat)
SFS=hp(d['sfs_um']*1000.0)                                   # vendor SEM-only height (nm), no AFM used
def brass_predict(meas):
    if meas.sum()<100: return SFS.copy()                     # SEM only: vendor shape-from-shading
    A=np.stack([GX[meas],GY[meas]],1)
    cx=np.linalg.lstsq(A,TX[meas],rcond=None)[0]; cy=np.linalg.lstsq(A,TY[meas],rcond=None)[0]
    hb=hp(frankot(cx[0]*GX+cx[1]*GY,cy[0]*GX+cy[1]*GY))
    M=np.stack([SFS[meas],hb[meas]],1); w=np.linalg.lstsq(M,target[meas],rcond=None)[0]   # blend vendor SfS + our calibrated BSD height
    h=w[0]*SFS+w[1]*hb
    return np.where(meas,target,h)
def score_b(h): return np.corrcoef(h[em],target[em])[0,1] if np.std(h[em])>0 else 0.0
def run_brass(strategy,K=15,seed=0):
    rng=np.random.default_rng(seed); meas=np.zeros_like(vb); done=set(); sc=[]
    relief=ndi.uniform_filter(np.hypot(GX,GY),bpat)       # where BSD sees strong slopes = where height errors are largest
    for k in range(K+1):
        h=brass_predict(meas); sc.append(score_b(h))
        if k==K: break
        left=[c for c in bcand if c not in done]
        if strategy=='uncertainty':
            # prefer strong-relief patches far from already measured ones
            dist=ndi.distance_transform_edt(~meas) if meas.any() else np.ones_like(relief)*1e3
            c=max(left,key=lambda c: relief[c[0]+bpat//2,c[1]+bpat//2]*min(dist[c[0]+bpat//2,c[1]+bpat//2],2*bpat))
        else: c=left[rng.integers(len(left))]
        done.add(c); meas[c[0]:c[0]+bpat,c[1]:c[1]+bpat]=True
    return np.array(sc)
Kb=15
ba=run_brass('uncertainty',Kb); br=np.mean([run_brass('random',Kb,s) for s in range(10)],0)
frac_b=bpat**2/vb.sum()
print('brass r: SEM only',round(ba[0],3),' after 1 active',round(ba[1],3),'random',round(br[1],3),' after 5:',round(ba[5],3),round(br[5],3),' after 15:',round(ba[15],3),round(br[15],3))
json.dump(dict(polymer=dict(patch_um=2.0,patch_area_frac=float(frac_p),active=pa.tolist(),random=pr.tolist()),
               brass=dict(patch_um=3.0,patch_area_frac=float(frac_b),active=ba.tolist(),random=br.tolist())),open('loop_results.json','w'),indent=1)
fig,ax=plt.subplots(1,2,figsize=(21,8))
k=np.arange(Kp+1); ax[0].plot(k*frac_p*100,pa,'o-',lw=3,ms=8,color='tab:blue',label='Uncertainty-guided FIRE patches'); ax[0].plot(k*frac_p*100,pr,'s-',lw=3,ms=7,color='0.5',label='Random FIRE patches (mean of 10)')
ax[0].set_xlabel('Area measured by FIRE (%)',fontsize=22); ax[0].set_ylabel('F1 of soft-domain map (whole field)',fontsize=22); ax[0].set_title('(a) Polymer: SEM-only map + FIRE patches',fontsize=23)
k=np.arange(Kb+1); ax[1].plot(k*frac_b*100,ba,'o-',lw=3,ms=8,color='tab:blue',label='Relief-guided AFM patches'); ax[1].plot(k*frac_b*100,br,'s-',lw=3,ms=7,color='0.5',label='Random AFM patches (mean of 10)')
ax[1].set_xlabel('Area measured by AFM (%)',fontsize=22); ax[1].set_ylabel('r of height map vs full AFM',fontsize=22); ax[1].set_title('(b) Brass: SEM-only height (vendor SfS) + AFM patches',fontsize=23)
for a in ax: a.legend(loc='lower right',fontsize=17,frameon=False); a.set_ylim(0,1); a.tick_params(labelsize=19); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('loop_predict_measure.png',dpi=95)
