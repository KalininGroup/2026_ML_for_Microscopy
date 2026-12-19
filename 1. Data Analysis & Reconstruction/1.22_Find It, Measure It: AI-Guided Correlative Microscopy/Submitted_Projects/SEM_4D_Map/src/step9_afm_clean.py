"""Polymer AFM clean-up: plane + row levelling, trace/retrace and AFM/FIRE-scan consensus, spike removal.
Validation: two independent scans (AFM contact topography vs FIRE topography) should agree better after cleaning."""
import glob, json, numpy as np, tifffile, cv2
from scipy import ndimage as ndi
P=glob.glob('datasets/**/data/Polymer/fine_area/SEM_BSD_AFM/',recursive=True)[0]
rd=lambda f: tifffile.imread(P+f).astype(np.float64)
raw={k:rd(f) for k,f in [('afm_tr','afm_topography_trace.tif'),('afm_re','afm_topography_retrace.tif'),('fire_tr','fire_topography_trace.tif'),('fire_re','fire_topography_retrace.tif')]}
proc={'afm':rd('afm_topography_trace_processed.tif'),'fire':rd('fire_topography_trace_processed.tif')}
def plane(a):
    H,W=a.shape; yy,xx=np.mgrid[:H,:W]; A=np.c_[np.ones(a.size),xx.ravel(),yy.ravel()]
    c=np.linalg.lstsq(A,a.ravel(),rcond=None)[0]; return a-(A@c).reshape(a.shape)
def level_rows(a, it=2):
    b=plane(a)
    for _ in range(it):
        mask=np.abs(b-np.median(b))<3*1.4826*np.median(np.abs(b-np.median(b)))   # ignore features when levelling
        off=np.array([np.median(r[m]) if m.sum()>20 else np.median(r) for r,m in zip(b,mask)]); b=b-off[:,None]
    return b
def despike(a,k=5.0,size=5):
    med=ndi.median_filter(a,size); r=a-med; s=1.4826*np.median(np.abs(r)); bad=np.abs(r)>k*s
    return np.where(bad,med,a), bad.mean()
def shift_to(a,ref):
    A=(a-a.mean())/a.std(); R=(ref-ref.mean())/ref.std()
    (dx,dy),resp=cv2.phaseCorrelate(R.astype(np.float32),A.astype(np.float32))
    M=np.float32([[1,0,-dx],[0,1,-dy]]); return cv2.warpAffine(a.astype(np.float32),M,a.shape[::-1],borderMode=cv2.BORDER_REFLECT).astype(np.float64),(dy,dx),resp
L={k:level_rows(v) for k,v in raw.items()}
# align the other three scans to the AFM trace
ref=L['afm_tr']; al={'afm_tr':ref}; shifts={}
for k in ['afm_re','fire_tr','fire_re']: al[k],shifts[k],_=shift_to(L[k],ref)
# consensus per scan: trace/retrace agree -> keep mean; disagree -> take the one closer to its local median
def consensus(a,b):
    d=np.abs(a-b); s=1.4826*np.median(d); m=(a+b)/2
    ma=np.abs(a-ndi.median_filter(a,5)); mb=np.abs(b-ndi.median_filter(b,5))
    return np.where(d<4*s,m,np.where(ma<mb,a,b)), float((d>=4*s).mean())
afm_c,f_afm=consensus(al['afm_tr'],al['afm_re']); fire_c,f_fire=consensus(al['fire_tr'],al['fire_re'])
afm_c,sp_a=despike(afm_c); fire_c,sp_f=despike(fire_c)
afm_c=level_rows(afm_c,1); fire_c=level_rows(fire_c,1)
# metrics
hp=lambda x: ndi.gaussian_filter(x,1)-ndi.gaussian_filter(x,25)
def stripe(a): r=np.median(a,1); return float(np.median(np.abs(np.diff(r)))*1000)           # nm, row-to-row offset
def spikes(a): r=a-ndi.median_filter(a,5); s=1.4826*np.median(np.abs(r)); return float((np.abs(r)>6*s).mean()*100)
pa,_,_=shift_to(proc['fire'],proc['afm'])
agree_before=float(np.corrcoef(hp(proc['afm']).ravel(),hp(pa).ravel())[0,1])
agree_after=float(np.corrcoef(hp(afm_c).ravel(),hp(fire_c).ravel())[0,1])
res=dict(scan_shifts_px={k:[round(float(v[0]),2),round(float(v[1]),2)] for k,v in shifts.items()},
  trace_retrace_disagree_pct=dict(afm=round(f_afm*100,2),fire=round(f_fire*100,2)),despiked_pct=dict(afm=round(sp_a*100,2),fire=round(sp_f*100,2)),
  row_offset_nm=dict(vendor_processed=round(stripe(proc['afm']),3),cleaned=round(stripe(afm_c),3)),
  spike_pct=dict(vendor_processed=round(spikes(proc['afm']),3),cleaned=round(spikes(afm_c),3)),
  range_p01_p999_nm=dict(vendor_processed=np.round(np.percentile(proc['afm'],[0.1,99.9])*1000,1).tolist(),cleaned=np.round(np.percentile(afm_c,[0.1,99.9])*1000,1).tolist()),
  independent_scan_agreement_r=dict(vendor_processed=round(agree_before,3),cleaned=round(agree_after,3)))
print(json.dumps(res,indent=1))
np.save('poly_afm_clean_native.npy',afm_c.astype(np.float32)); np.save('poly_fire_topo_clean_native.npy',fire_c.astype(np.float32))
json.dump(res,open('poly_afm_clean.json','w'),indent=1)
