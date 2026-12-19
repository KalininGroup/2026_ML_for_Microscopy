"""Wire extras (run after wire_ms4.py): AFM row-offset share and agreement after row levelling, uniqueness of placing the 60 um field in the overview."""
import json, numpy as np
J=json.load(open('wire_multiscale.json')); z=np.load('wire_ms_arrays.npz'); A,B=z['A'],z['B']
mm=np.zeros_like(A,bool); mm[15:-15,15:-15]=True
D=(A-B)[15:-15,15:-15]; ro=D.mean(1,keepdims=True)
s=J['afm_two_scans']; s['diff_variance_from_row_offsets']=round(float(1-np.var(D-ro)/np.var(D)),3)
Ar=A-np.median(A,1,keepdims=True); Br=B-np.median(B,1,keepdims=True)
s['after_row_leveling']={'r':round(float(np.corrcoef(Ar[mm],Br[mm])[0,1]),3),'rms_diff_nm':round(float((Ar-Br)[mm].std()),1),'rms_height_nm':round(float(Ar[mm].std()),1)}
json.dump(J,open('wire_multiscale.json','w'),indent=1); print(s)
# uniqueness of placing the 60 um field in the overview (peaks saved by wire_ms2.py)
v=np.load('wire_loc_peaks.npy'); J['locate_60_in_700']['n_peaks_within_0.1_of_best']=int((v>=v[0]-0.1).sum())
J['eds60_effective_blur']['note']='raw fit sigma 0.18 um; synthetic test shows the fit underestimates (true 0.24 -> 0.18), so corrected sigma ~0.25 um, FWHM ~0.6 um'
json.dump(J,open('wire_multiscale.json','w'),indent=1)
