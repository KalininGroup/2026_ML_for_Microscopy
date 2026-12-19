import sys, json, numpy as np, tifffile
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
D=sys.argv[1].rstrip('/')+'/' if len(sys.argv)>1 else __import__('glob').glob('datasets/**/data/Brass/',recursive=True)[0]
PX=0.02787
reg=json.load(open('registration_result.json'))
r=lambda f: tifffile.imread(D+f).astype(np.float64)
se=r('SEM_BSD_AFM/sem_secondary_electron.tif')
q={k:r(f'SEM_BSD_AFM/bsd_{k}.tif') for k in ['NW','NE','SW','SE']}
bad=np.isnan(q['NW'])
for k in q: q[k]=np.where(bad,np.nanmedian(q[k]),q[k])
S=sum(q.values())
gx=((q['NE']+q['SE'])-(q['NW']+q['SW']))/S; gy=((q['NW']+q['NE'])-(q['SW']+q['SE']))/S
hp=lambda a,s1=2,s2=25: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)
afm=np.load('afm_registered_on_sem.npy'); va=np.isfinite(afm)&~bad
zn=np.load(D+'EDS/eds_Zn_map_on_sem_grid.npy'); cu=np.load(D+'EDS/eds_Cu_map_on_sem_grid.npy'); zf=zn/(zn+cu)

# ---------- Task 2: height from calibrated BSD slopes (Frankot-Chellappa) ----------
C=np.array(reg['bsd_to_slope_matrix'])
p=C[0,0]*hp(gx)+C[0,1]*hp(gy); qy=C[1,0]*hp(gx)+C[1,1]*hp(gy)
def frankot(p,q):
    H,W=p.shape; wx=np.fft.fftfreq(W)*2*np.pi; wy=np.fft.fftfreq(H)*2*np.pi
    WX,WY=np.meshgrid(wx,wy); den=WX**2+WY**2; den[0,0]=1
    Z=(-1j*WX*np.fft.fft2(p)-1j*WY*np.fft.fft2(q))/den; Z[0,0]=0
    return np.real(np.fft.ifft2(Z))*PX
h_bsd=frankot(p,qy)
af=np.where(va,afm,np.nanmedian(afm))
h_afm_bp=hp(af,1,25); h_bsd_bp=hp(h_bsd,1,25)
me=ndi.binary_erosion(va,iterations=30)
r_h=np.corrcoef(h_bsd_bp[me],h_afm_bp[me])[0,1]
k=np.dot(h_bsd_bp[me],h_afm_bp[me])/np.dot(h_bsd_bp[me],h_bsd_bp[me])
rms=np.sqrt(np.mean((k*h_bsd_bp[me]-h_afm_bp[me])**2)); rms_afm=np.std(h_afm_bp[me])
# honest check: fit BSD->slope matrix on one half of the AFM overlap, test height on the other half
dxa_,dya_=np.gradient(ndi.gaussian_filter(af,2),PX)
ys=np.where(me.any(1))[0]; ymid=(ys.min()+ys.max())//2
cv=[]
for tr,te in [(np.arange(1000)<ymid,np.arange(1000)>=ymid),(np.arange(1000)>=ymid,np.arange(1000)<ymid)]:
    mtr=me&tr[:,None]; mte=me&te[:,None]
    A=np.stack([hp(gx)[mtr],hp(gy)[mtr]],1)
    Cc=np.stack([np.linalg.lstsq(A,hp(dxa_)[mtr],rcond=None)[0],np.linalg.lstsq(A,hp(dya_)[mtr],rcond=None)[0]])
    hb=hp(frankot(Cc[0,0]*hp(gx)+Cc[0,1]*hp(gy),Cc[1,0]*hp(gx)+Cc[1,1]*hp(gy)),1,25)
    cv.append(np.corrcoef(hb[mte],h_afm_bp[mte])[0,1])
print('Task2 held-out half r =',np.round(cv,3))
print(f'Task2: band-passed height r={r_h:.3f}, residual RMS={rms*1000:.1f} nm vs AFM RMS={rms_afm*1000:.1f} nm, scale k={k:.2f}')

# ---------- Task 1: contrast-source map with uncertainty ----------
# composition: 2-phase GMM on EDS Zn fraction (EDS native pixel ~0.44 um)
gm=GaussianMixture(2,random_state=0).fit(zf[::4,::4].reshape(-1,1))
order=np.argsort(gm.means_.ravel()); post=gm.predict_proba(zf.reshape(-1,1))[:,order].reshape(zf.shape+(2,))
phase=(post[...,1]>0.5).astype(int)   # 1 = Zn-rich
# boundary band: within EDS pixel (0.44um) + registration uncertainty (~0.2um) of a phase boundary
edge=ndi.binary_dilation(ndi.morphological_gradient(phase,size=3)>0,iterations=int(round(0.64/PX)))
p_conf=np.maximum(post[...,0],post[...,1])
# topography: slope magnitude from AFM where available, else calibrated BSD slope
dxa,dya=np.gradient(ndi.gaussian_filter(af,2),PX); slope_afm=np.hypot(hp(dxa,0.5,25),hp(dya,0.5,25))
slope_bsd=np.hypot(p,qy)*abs(k)
slope=np.where(va,slope_afm,slope_bsd)
flat_ref=np.median(slope[va]); mad=np.median(np.abs(slope[va]-flat_ref))
relief=slope>flat_ref+3*1.4826*mad
relief=ndi.binary_opening(relief,iterations=1)
# SE/BSD local contrast that needs explaining
c_se=np.abs(hp(se,1,25)); c_se/=np.percentile(c_se,99)
# inclusion = large connected relief blob with SE+BSD-sum anomaly
lab,n=ndi.label(ndi.binary_closing(relief,iterations=3)); sizes=ndi.sum(np.ones_like(lab),lab,range(1,n+1))
big=np.isin(lab,1+np.where(sizes>2000)[0])
# classes
cls=np.zeros(se.shape,int)   # 0 Cu-rich flat,1 Zn-rich flat
cls[phase==1]=1
cls[relief]=2               # relief (scratch/pit)
cls[edge&~relief]=3         # composition boundary, uncertain
cls[edge&relief]=4          # mixed: relief on phase boundary
cls[big]=5                  # inclusion (relief + SE/BSD anomaly)
names=['Cu-rich phase (flat)','Zn-rich phase (flat)','Surface relief','Phase boundary (uncertain)','Mixed: relief + boundary','Inclusion']
frac={names[i]:round(float((cls==i).mean())*100,1) for i in range(6)}
# which explains SE contrast?
strong=c_se>0.5
expl={'relief or inclusion':float(np.isin(cls,[2,4,5])[strong].mean()), 'phase boundary only':float((cls==3)[strong].mean()), 'unexplained':float(np.isin(cls,[0,1])[strong].mean())}
print('class area %',frac); print('strong SE contrast explained by:',{k_:round(v*100,1) for k_,v in expl.items()})
np.savez_compressed('brass_maps.npz',cls=cls,phase=phase,p_conf=p_conf,relief=relief,h_bsd=h_bsd*k,afm=afm,se=se,S=S,zf=zf,slope=slope,va=va,h_bsd_bp=h_bsd_bp*k,h_afm_bp=h_afm_bp)
json.dump(dict(task2_heldout_r=[float(x) for x in cv],task2_r=r_h,task2_rms_nm=rms*1000,afm_rms_nm=rms_afm*1000,class_area_pct=frac,se_contrast_explained_pct={k_:round(v*100,1) for k_,v in expl.items()},
  gmm_means=gm.means_.ravel()[order].tolist()),open('maps_summary.json','w'),indent=1)
