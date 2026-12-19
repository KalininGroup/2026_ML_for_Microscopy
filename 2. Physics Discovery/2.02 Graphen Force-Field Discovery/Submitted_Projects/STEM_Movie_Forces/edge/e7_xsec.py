"""Link edge-C loss rates to displacement thresholds with the McKinley-Feshbach cross section (100 keV, C).
Data: lost within 5 frames: edge C bonded to Si 175/530, edge C far from Si 1642/7698 (e3_edge_K5.json).
Dose 4.2e9 e/frame (Kalinin et al. 2021) over our lattice-calibrated field (512 px x 0.0157 nm/px)."""
import numpy as np, json
from scipy.optimize import brentq
me=510998.95; E=100e3; M=12.0*931.494e6; Z=6; ER=13.6057; a0=0.529177; alpha=1/137.036
g=1+E/me; beta2=1-1/g**2; b=np.sqrt(beta2)
Tm=2*E*(E+2*me)/(M)   # eV, max transfer (light electron, heavy nucleus)
def sig(Td):  # barn
    if Td>=Tm: return 0.0
    x=Tm/Td
    pre=4*np.pi*a0**2*Z**2*ER**2/me**2*(1-beta2)/beta2**2   # A^2
    br=(x-1)-beta2*np.log(x)+np.pi*alpha*Z*b*(2*(np.sqrt(x)-1)-np.log(x))
    return pre*br/1e-8
S=json.load(open('scale.json')); fov=512*S['scale_nm_per_px']*10  # A
dose=4.2e9/fov**2   # e/A^2 per frame
def per_frame(p5): return 1-(1-p5)**(1/5)
out=dict(Tmax_eV=round(Tm,2),fov_A=round(fov,1),dose_e_per_A2_frame=dose)
for lab,k,n in [('near_Si',175,530),('far',1642,7698)]:
    p=per_frame(k/n); s=p/dose/1e-8
    Td=brentq(lambda T: sig(T)-s,1,Tm-1e-6)
    out[lab]=dict(p5=k/n,p_frame=round(p,4),sigma_barn=round(s,2),Td_eV=round(Td,2))
out['data_dTd_eV']=round(out['near_Si']['Td_eV']-out['far']['Td_eV'],2)
# sensitivity: field 2x (paper's 16 nm) -> dose /4
for f in (0.5,2):
    d2=dose/f**2; out[f'Td_if_fov_x{f}']={lab:round(brentq(lambda T: sig(T)-per_frame(k/n)/d2/1e-8,1,Tm-1e-6),2) for lab,k,n in [('near_Si',175,530),('far',1642,7698)]}
# what a model dE would give, if dTd = dE (upper bound), starting from the data's far-edge Td
out['ratio_if_dTd']={dE:round(sig(out['far']['Td_eV']+dE)/sig(out['far']['Td_eV']),2) if out['far']['Td_eV']+dE>0 else None for dE in (-0.25,-0.5,-1.0,-1.5,-2.0)}
print(json.dumps(out,indent=1)); json.dump(out,open('edge/e7_xsec.json','w'),indent=1)
