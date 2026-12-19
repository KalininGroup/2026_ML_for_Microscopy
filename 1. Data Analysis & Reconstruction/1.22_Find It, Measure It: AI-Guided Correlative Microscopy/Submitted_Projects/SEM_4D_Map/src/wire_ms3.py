import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
W=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(W+f).astype(np.float32))
nb7=t('eds_Nb_700um_1000px.tif'); cu7=t('eds_Cu_700um_1000px.tif'); se7=t('se_700um_1000px.tif')
nb6=t('eds_Nb_60um_1000px.tif'); cu6=t('eds_Cu_60um_1000px.tif'); se6=t('se_60um_4000px.tif')
L=np.load('wire_ms_loc.npz'); core=L['core']
out={}
# 1) subelement pitch at both scales (autocorrelation, first ring)
def pitch(img,px,rmin_um,rmax_um):
    a=img-ndi.gaussian_filter(img,25/px*0.0+ (20/px)); a-=a.mean()
    F=np.fft.fft2(a); ac=np.fft.fftshift(np.real(np.fft.ifft2(np.abs(F)**2))); ac/=ac.max()
    cy,cx=np.array(ac.shape)//2; y,x=np.indices(ac.shape); r=np.hypot(y-cy,x-cx)*px
    rb=np.arange(rmin_um,rmax_um,px); prof=[ac[(r>=b)&(r<b+px)].mean() for b in rb]
    return rb[int(np.argmax(prof))]+px/2
# overview: interior square of core
cy,cx=int(L['cy']),int(L['cx']); h=200
sub7=(nb7-cu7)[cy-h:cy+h,cx-h:cx+h]
p7=pitch(sub7,0.7,8,40); p6=pitch(ndi.gaussian_filter(nb6-cu6,3),0.06,8,40)
out['subelement_pitch_um']={'overview_700':round(float(p7),1),'zoom_60':round(float(p6),1)}
# filament pitch at 60 (small scale)
out['filament_pitch_um_60']=round(float(pitch(ndi.gaussian_filter(nb6,1),0.06,1.0,5)),2)
# 2) filament segmentation at 60 um (EDS Nb, 0.06 um/px) and SE-based (0.015 um/px)
nbs=ndi.gaussian_filter(nb6,1.5); th=threshold_otsu(nbs); fil=nbs>th
fil=ndi.binary_opening(fil,iterations=1)
lab,n=ndi.label(fil); areas=np.bincount(lab.ravel())[1:]*0.06**2; areas=areas[areas>0.2]
d=2*np.sqrt(areas/np.pi)
out['filaments_60']={'n':int(len(d)),'eq_diam_median_um':round(float(np.median(d)),2),'p10':round(float(np.percentile(d,10)),2),'p90':round(float(np.percentile(d,90)),2),'Nb_area_fraction':round(float(fil.mean()),3)}
# 3) effective EDS resolution at 60: blur SE-derived filament mask to best match Nb map
se1=cv2.resize(se6,(1000,1000),interpolation=cv2.INTER_AREA)
# align SE to EDS (shift known ~ (0.6,1.44) um) by phase correlation on smoothed images
a=ndi.gaussian_filter(se1,3); b=ndi.gaussian_filter(nb6,3)
sh,_=cv2.phaseCorrelate((b-b.mean()).astype(np.float64),(a-a.mean()).astype(np.float64))
se1=cv2.warpAffine(se1,np.float32([[1,0,-sh[0]],[0,1,-sh[1]]]),(1000,1000),borderMode=cv2.BORDER_REFLECT)
ses=ndi.gaussian_filter(se1,1.0); semask=(ses>threshold_otsu(ses)).astype(np.float32)
# choose polarity
if np.corrcoef(semask.ravel(),nb6.ravel())[0,1]<0: semask=1-semask
m=np.zeros_like(nb6,bool); m[40:-40,40:-40]=True
rs=[]
for s_um in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2]:
    rs.append((s_um,float(np.corrcoef(ndi.gaussian_filter(semask,s_um/0.06)[m],nb6[m])[0,1])))
out['eds60_vs_SEmask_r_by_blur_sigma_um']=[(a,round(b,3)) for a,b in rs]
sbest=max(rs,key=lambda x:x[1]); out['eds60_effective_sigma_um']=sbest[0]; out['se_eds_shift_px']=[round(sh[0],2),round(sh[1],2)]
# Kanaya-Okayama range at 15 kV
def ko(A,Z,rho,E=15): return 0.0276*A*E**1.67/(Z**0.889*rho)
out['KO_range_um_15kV']={'Cu':round(ko(63.55,29,8.96),2),'Nb':round(ko(92.91,41,8.57),2),'Nb3Sn':round(ko((3*92.91+118.71)/4,(3*41+50)/4,8.9),2)}
# 4) forward model: what should the overview look like if it were the zoom degraded to 0.7 um/px?
def degrade(a,sig_um):
    a=ndi.gaussian_filter(a,sig_um/0.06); return cv2.resize(a,(86,89),interpolation=cv2.INTER_AREA)
d6=degrade(nb6,0.7)   # beam+pixel
def cv(x): return float(np.std(x)/np.mean(x))
# compare with random interior windows in overview
rng=np.random.default_rng(0); cvs=[]; fil_vis=[]
dist=ndi.distance_transform_edt(core)
for _ in range(400):
    y=rng.integers(0,1000-89); x=rng.integers(0,1000-86)
    if dist[y+44,x+43]<120: continue
    w=nb7[y:y+89,x:x+86]; cvs.append(cv(w))
out['contrast_CV']={'zoom_degraded_to_overview':round(cv(d6),3),'overview_windows_median':round(float(np.median(cvs)),3),'overview_p10_p90':[round(float(np.percentile(cvs,10)),3),round(float(np.percentile(cvs,90)),3)],'zoom_native':round(cv(nb6),3)}
# noise in overview interior: difference to 2px smooth
inner=dist>150
hf=nb7-ndi.gaussian_filter(nb7,1.5); out['overview_noise_frac_of_signal_std']=round(float(np.std(hf[inner])/np.std(nb7[inner])),2)
# how many filaments resolvable at overview: diameter > 2 px*0.7 and > EDS sigma*2.355
out['fraction_filaments_larger_than_2px_overview']=round(float(np.mean(d>1.4)),2)
# 5) AFM: repeatability spectrum (two scans of same 20um area)
a60=t('afm_topography_retrace_60um_500px.tif'); a20=t('afm_topography_retrace_20um_500px.tif')
def lev(a):
    y,x=np.mgrid[:500,:500]/500.; A=np.c_[np.ones(a.size),x.ravel(),y.ravel(),x.ravel()**2,y.ravel()**2,(x*y).ravel()]
    c=np.linalg.lstsq(A,a.ravel(),rcond=None)[0]; return a-(A@c).reshape(a.shape)
A,B=lev(a60)*1000,lev(a20)*1000
mm=np.zeros_like(A,bool); mm[15:-15,15:-15]=True
out['afm_two_scans']={'r_after_quadratic_level':round(float(np.corrcoef(A[mm],B[mm])[0,1]),3),'rms_height_nm':round(float(A[mm].std()),1),'rms_diff_nm':round(float((A-B)[mm].std()),1)}
# gain between scans (scale mismatch?)
k=np.polyfit(B[mm],A[mm],1)[0]; out['afm_two_scans']['gain_A_vs_B']=round(float(k),3)
out['afm_two_scans']['rms_diff_after_gain_nm']=round(float((A-k*B)[mm].std()),1)
for s in [2,5,10]:
    hp=lambda z: z-ndi.gaussian_filter(z,s)
    out['afm_two_scans'][f'r_highpass_{s*0.04:.2f}um']=round(float(np.corrcoef(hp(A)[mm],hp(B)[mm])[0,1]),3)
json.dump(out,open('wire_multiscale.json','w'),indent=1); print(json.dumps(out,indent=1))
np.savez('wire_ms_arrays.npz',fil=fil,semask=semask,d6=d6,A=A,B=B,diam=d)
