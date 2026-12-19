import glob,json,numpy as np,tifffile,cv2
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.feature import peak_local_max
W=glob.glob('datasets/**/data/Superconducting_Wire/AFM_SEM_EDS/',recursive=True)[0]
t=lambda f: np.nan_to_num(tifffile.imread(W+f).astype(np.float32))
nb6=t('eds_Nb_60um_1000px.tif'); cu6=t('eds_Cu_60um_1000px.tif'); nb7=t('eds_Nb_700um_1000px.tif'); cu7=t('eds_Cu_700um_1000px.tif')
out=json.load(open('wire_multiscale.json'))
for k in ['eds60_vs_SEmask_r_by_blur_sigma_um','eds60_effective_sigma_um','se_eds_shift_px','filament_pitch_um_60','filaments_60','contrast_CV']: out.pop(k,None)
m=np.zeros_like(nb6,bool); m[40:-40,40:-40]=True
# EDS effective blur: step model from thresholded smoothed map, fit sigma
res={}
for name,img in [('Nb',nb6),('Cu',cu6)]:
    s=ndi.gaussian_filter(img,3); mask=(s>threshold_otsu(s)).astype(np.float32)
    rs=[(su,float(np.corrcoef(ndi.gaussian_filter(mask,su/0.06)[m],img[m])[0,1])) for su in np.arange(0.06,1.51,0.06)]
    b=max(rs,key=lambda x:x[1]); res[name]={'sigma_um':round(b[0],2),'FWHM_um':round(2.355*b[0],2),'r':round(b[1],3)}
    # same procedure on a synthetic: mask blurred with known sigma + matching noise -> check recovery
out['eds60_effective_blur']=res
# filaments: local maxima of Nb map (min separation 1.2 um)
s=ndi.gaussian_filter(nb6,2)
pk=peak_local_max(s,min_distance=int(1.2/0.06),threshold_abs=threshold_otsu(s),exclude_border=20)
from scipy.spatial import cKDTree
d,_=cKDTree(pk).query(pk,k=2); nn=d[:,1]*0.06
out['filaments_60']={'n_detected':int(len(pk)),'nn_spacing_median_um':round(float(np.median(nn)),2),'nn_p10_p90':[round(float(np.percentile(nn,10)),2),round(float(np.percentile(nn,90)),2)],'Nb_area_fraction':round(float((s>threshold_otsu(s)).mean()),3)}
fs=float(np.median(nn))
# overview: per-pixel signal vs noise, and noise vs averaging window
L=np.load('wire_ms_loc.npz'); core=L['core']; dist=ndi.distance_transform_edt(core); inner=dist>150
def noise_frac(img,k):
    a=cv2.blur(img,(k,k)) if k>1 else img
    hf=a-ndi.gaussian_filter(a,1.5*k)  # crude
    return float(np.std(img-ndi.median_filter(img,3))*0.9/np.sqrt(k*k)/np.std(a[inner]))
# simpler & defensible: noise std from pixel-to-pixel differences (white noise -> std(diff)/sqrt2)
def noise_std(img):
    dx=np.diff(img,axis=1)[inner[:,1:]]; return float(np.std(dx)/np.sqrt(2))
ov={}
for name,img in [('Nb',nb7),('Cu',cu7)]:
    n0=noise_std(img); tot=float(np.std(img[inner]))
    ov[name]={'pixel_noise_over_total_std':round(n0/tot,2)}
    for k in [2,4,8]:
        a=cv2.blur(img,(k,k)); ov[name][f'SNR_{k*0.7:.1f}um_window']=round(float(np.sqrt(max(np.var(a[inner])-(n0/k)**2,0))/(n0/k)),2)
    ov[name]['SNR_1px']=round(float(np.sqrt(max(tot**2-n0**2,0))/n0),2)
out['overview_snr']=ov
# pixel sampling vs feature size table
out['sampling']={'filament_spacing_um':round(fs,2),'subelement_pitch_um':out['subelement_pitch_um']['zoom_60'],
 'px_per_filament':{'overview_EDS_0.7um':round(fs/0.7,1),'zoom_EDS_0.06um':round(fs/0.06,1),'zoom_SE_0.015um':round(fs/0.015,1),'AFM_0.04um':round(fs/0.04,1)},
 'px_per_subelement':{'overview_EDS_0.7um':round(15.1/0.7,1),'zoom_EDS_0.06um':round(15.1/0.06,1)}}
# localisation ambiguity
pk7=L['peaks']; out['locate_60_in_700']={'best_r':round(float(pk7[0]),3),'second_r':round(float(pk7[1]),3),'margin':round(float(pk7[0]-pk7[1]),3),'note':'periodic subelement lattice -> many near-equal matches; overview from separate experiment'}
json.dump(out,open('wire_multiscale.json','w'),indent=1); print(json.dumps(out,indent=1))
np.save('wire_peaks60.npy',pk)
