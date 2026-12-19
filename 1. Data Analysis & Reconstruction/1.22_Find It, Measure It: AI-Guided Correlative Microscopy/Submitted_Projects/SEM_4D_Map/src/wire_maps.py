import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture
Wd=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: tifffile.imread(Wd+f).astype(np.float32)
PX=0.06
nb,cu,sn,ta=[t(f'eds_{e}_60um_1000px.tif') for e in ['Nb','Cu','Sn','Ta']]
se=cv2.resize(t('se_60um_4000px.tif'),(1000,1000),interpolation=cv2.INTER_AREA)
a=t('afm_topography_retrace_60um_500px.tif')
# SE frame is offset from the EDS frame: find shift by cross-correlation with the Nb fraction map, then undo it
_tot=nb+cu+1e-6; _f=ndi.gaussian_filter(nb/_tot,1.5); _s=ndi.gaussian_filter(se,2)
_a=(_s-_s.mean())/_s.std(); _b=(_f-_f.mean())/_f.std()
_c=np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(_a)*np.conj(np.fft.fft2(_b)))))/_a.size
_iy,_ix=np.unravel_index(np.argmax(np.abs(_c)),_c.shape); se_shift=(_iy-500,_ix-500)
se=cv2.warpAffine(se,np.float32([[1,0,-se_shift[1]],[0,1,-se_shift[0]]]),(1000,1000),borderValue=float(np.median(se)))
print('SE->EDS shift (px y,x):',se_shift,'=',[round(v*PX,2) for v in se_shift],'um, r=',round(float(_c[_iy,_ix]),3))
# registration found by template matching: AFM is a ~20 um field at (x,y)=(293,295) px of the 60 um EDS grid
x0,y0,npx=293,295,int(round(20/PX))
# refine scale 19-21 um and offset
best=(-1,)
ref=ndi.gaussian_filter(nb,2)-ndi.gaussian_filter(cu,2); R=ref-ndi.gaussian_filter(ref,40)
A0=a-ndi.gaussian_filter(a,40)
for f in np.arange(19.0,21.01,0.25):
    n=int(round(f/PX)); T=cv2.resize(A0,(n,n),interpolation=cv2.INTER_AREA)
    m=cv2.matchTemplate(R.astype(np.float32),T.astype(np.float32),cv2.TM_CCOEFF_NORMED); _,c,_,loc=cv2.minMaxLoc(m)
    if c>best[0]: best=(c,f,loc,n)
c,field,(x0,y0),n=best
print(f'wire AFM: true field {field:.2f} um (labelled 60 um), offset x={x0*PX:.2f} y={y0*PX:.2f} um, r={c:.3f}')
afm=np.full((1000,1000),np.nan,np.float32); afm[y0:y0+n,x0:x0+n]=cv2.resize(a,(n,n),interpolation=cv2.INTER_AREA)
va=np.isfinite(afm)
# composition: filament (Nb-rich) vs Cu matrix from EDS (sum-normalised)
tot=nb+cu+1e-6; fnb=ndi.gaussian_filter(nb/tot,1.5)
gm=GaussianMixture(2,random_state=0).fit(fnb[::3,::3].reshape(-1,1)); o=np.argsort(gm.means_.ravel())
post=gm.predict_proba(fnb.reshape(-1,1))[:,o].reshape(1000,1000,2); phase=(post[...,1]>0.5).astype(int)  # 1 = Nb-rich filament
# height difference between phases (differential polishing)
af=np.where(va,afm,np.nan)
h_fil=np.nanmedian(af[(phase==1)&va]); h_cu=np.nanmedian(af[(phase==0)&va])
print(f'median height filament - Cu matrix = {(h_fil-h_cu)*1000:.0f} nm')
# SE contrast decomposition inside AFM field: SE ~ a*phase + b*height + c*|slope|
m=ndi.binary_erosion(va,iterations=5)
afz=np.where(va,afm,np.nanmedian(afm)); gyy,gxx=np.gradient(ndi.gaussian_filter(afz,1.5),PX); sl=np.hypot(gxx,gyy)
def r2(cols):
    X=np.stack([c[m] for c in cols]+[np.ones(m.sum())],1); y=se[m]; b,*_=np.linalg.lstsq(X,y,rcond=None); return 1-np.var(y-X@b)/np.var(y)
r_comp=r2([fnb]); r_topo=r2([afz,sl]); r_both=r2([fnb,afz,sl])
print(f'SE variance explained: composition {r_comp:.2f}, topography {r_topo:.2f}, both {r_both:.2f}')
# classes
edge=ndi.binary_dilation(ndi.morphological_gradient(phase,size=3)>0,iterations=3)   # EDS 60 nm px, blur ~ 2-3 px
med=np.median(sl[m]); mad=np.median(np.abs(sl[m]-med)); relief=va&(sl>med+3*1.4826*mad); relief=ndi.binary_opening(relief)
cls=np.where(phase==1,1,0); cls[relief]=2; cls[edge&~relief]=3; cls[edge&relief]=4
names=['Cu matrix (flat)','Nb-rich filament (flat)','Surface relief','Phase boundary (uncertain)','Mixed: relief + boundary']
np.savez_compressed('wire_maps.npz',cls=cls,phase=phase,afm=afm,va=va,se=se,fnb=fnb,sn=sn,ta=ta)
json.dump(dict(se_to_eds_shift_um=[float(v*PX) for v in se_shift],afm_true_field_um=float(field),afm_offset_um=[float(x0*PX),float(y0*PX)],afm_match_r=float(c),height_fil_minus_cu_nm=float((h_fil-h_cu)*1000),
  se_r2=dict(composition=float(r_comp),topography=float(r_topo),both=float(r_both)),
  class_pct={names[i]:round(float((cls==i).mean()*100),1) for i in range(5)}),open('wire_summary.json','w'),indent=1)
print(json.load(open('wire_summary.json'))['class_pct'])
