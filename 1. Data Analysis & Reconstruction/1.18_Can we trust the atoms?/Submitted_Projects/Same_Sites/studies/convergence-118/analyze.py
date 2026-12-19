"""Results for PROTOCOL.md from the saved planes. NumPy and SciPy only, no abTEM.
The gain is the one physics-118 uses: analyze118.disp is imported unchanged.
Usage: python -E -B analyze.py"""
import sys,json
from pathlib import Path
here=Path(__file__).resolve().parent;PHYS=here.parent/'physics-118';sys.path.insert(0,str(PHYS))
import numpy as np
import analyze118 as A
SEEDS=(118001,118002,118003,118004);VALID=(0,1,5);T=A.T3;FOCUS=(-8,-4,-2,0,2,4,8)
def gain(P,M,d=10):
    n=len(A.SITES);g=[float(np.mean((A.disp(P[i],0)-A.disp(M[i],0))[:,0])/(2*d)) for i in range(8)]
    return g,min(A.SITES[n:])
def blocks(load):
    per=[];sites=16
    for s in SEEDS:
        g,m=gain(*load(s));per.append(g);sites=min(sites,m)
    a=np.array(per);se=a.std(0,ddof=1)/2
    return dict(blocks=per,mean=a.mean(0).tolist(),se=se.tolist(),lo=(a.mean(0)-T*se).tolist(),hi=(a.mean(0)+T*se).tolist(),min_sites=int(sites))
def saved(scene,k):
    return lambda s:tuple(np.load(PHYS/'thermal'/('%s%s-%d-%d.npz'%(scene,sign,s,k)))['planes'] for sign in('+10','-10'))
out=dict(nm=A.NM,valid_nm=[A.NM[i] for i in VALID])
# convergence
C={}
for k in(4,8,16):C[str(k)]=blocks(saved('Ti',k))
C['32']=blocks(lambda s:tuple(np.load(here/'configs'/('Ti%s-%d-32.npz'%(sign,s)))['planes'] for sign in('+10','-10')))
old=json.loads((PHYS/'extra.json').read_text())['Ti10_by_configs']
for k in('4','8','16'):assert np.allclose(C[k]['mean'],old[k],atol=1e-12,rtol=0),k      # saved planes give the published numbers
step={A.NM[i]:abs(C['32']['mean'][i]-C['16']['mean'][i]) for i in VALID}
out['convergence']=dict(by_configs=C,step_16_to_32={str(n):v for n,v in step.items()},step_8_to_16={str(A.NM[i]):abs(C['16']['mean'][i]-C['8']['mean'][i]) for i in VALID},
    tolerance=0.01,C1_plane_passes={str(n):bool(v<0.01) for n,v in step.items()},C1_converged=bool(all(v<0.01 for v in step.values())),
    C2_upper_below_one=bool(all(C['32']['hi'][i]<1 for i in VALID)))
# defocus
F={}
for df in FOCUS:
    row={}
    for scene in('Ti','joint'):
        if df==0:row[scene]=blocks(saved(scene,8))
        else:row[scene]=blocks(lambda s,scene=scene,df=df:tuple(np.load(here/'focus'/('%s%s-%d-8-df%+d.npz'%(scene,sign,s,df)))['planes'] for sign in('+10','-10')))
    F['%+d'%df]=row
def ok(df):return F['%+d'%df]['Ti']['min_sites']==16 and F['%+d'%df]['joint']['min_sites']==16
inner=[df for df in FOCUS if abs(df)<=4];use=[df for df in inner if ok(df)];g=[F['%+d'%df]['Ti']['mean'][0] for df in use]
out['defocus']=dict(plane_nm=A.NM[0],by_defocus_nm=F,D1_readout_valid={'%+d'%df:bool(ok(df)) for df in FOCUS},
    D2_under_read_persists=bool(len(use)==len(inner) and all(F['%+d'%df]['Ti']['hi'][0]<1 for df in use)),
    D3_range_within_4nm=float(max(g)-min(g)) if g else None,D3_focus_sensitive=bool(g and max(g)-min(g)>0.05),
    D4_control_within_0p05={'%+d'%df:bool(abs(F['%+d'%df]['joint']['mean'][0]-1)<=0.05) for df in FOCUS})
(here/'results.json').write_text(json.dumps(out,indent=1))
c=out['convergence'];print('Ti-only gain at 3.1, 6.2, 18.7 nm by configurations per block:')
for k in('4','8','16','32'):print('  %2s: '%k+'  '.join('%.3f'%C[k]['mean'][i] for i in VALID))
print('step 16 to 32:',{k:round(v,4) for k,v in c['step_16_to_32'].items()},'| C1 converged:',c['C1_converged'],'| C2 upper interval below 1:',c['C2_upper_below_one'])
d=out['defocus'];print('3.1 nm gain by defocus (nm): Ti-only mean [interval] | whole column | sites')
for df in FOCUS:
    t,j=F['%+d'%df]['Ti'],F['%+d'%df]['joint'];print('  %+d: %.3f [%.3f, %.3f] | %.3f | %d'%(df,t['mean'][0],t['lo'][0],t['hi'][0],j['mean'][0],min(t['min_sites'],j['min_sites'])))
print('D2 under-read persists within 4 nm:',d['D2_under_read_persists'],'| D3 range: %s, sensitive: %s'%(d['D3_range_within_4nm'],d['D3_focus_sensitive']))
