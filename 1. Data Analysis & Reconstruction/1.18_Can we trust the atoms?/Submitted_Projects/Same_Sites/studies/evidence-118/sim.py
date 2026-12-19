"""Imposed against recovered displacement from saved renders. NumPy and SciPy only. Usage: python -E -B sim.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent;phys=root/'physics-118'
sys.path.insert(0,str(phys));from readout import fourier,gaussian,refs,score,a,pixel
PIX=pixel[0];T3=3.182;NM=[round(3.124*k,1) for k in range(1,9)];SEEDS=(118001,118002,118003,118004);SITES=[]
def disp(tile):
    y,x=np.indices((160,160));res=[]
    for phase in range(4):
        rng=np.random.default_rng(1181600+phase);origin=79.5+rng.uniform(-.5,.5,2);u,v=(x-origin[0])*PIX/a,(y-origin[1])*PIX/a
        im=fourier(tile,u,v);im=np.maximum(0.,im)/im.max();d=score(gaussian(im),refs(0,0,origin,PIX),PIX);SITES.append(int(np.isfinite(d[:,0]).sum()));res.append(np.nanmean(d,0))
    return np.array(res)
def rec(P,M):return [float(np.mean((disp(P[i])-disp(M[i]))[:,0])/2) for i in range(8)]   # pm, half the +d minus -d reading
def th(kind,d,seed,sign):
    n='%s%+d-%d-4.npz'%(kind,sign*d,seed);f=here/'renders'/n
    return np.load(f if f.exists() else phys/'thermal'/n)['planes']
out=dict(nm=NM,imposed_pm=[5,10,20],panel_index=[0,1,5],thermal={},static={},static_3p1nm={})
C=json.loads((phys/'calibration.json').read_text())['gains']
for kind in('Ti','joint'):
    out['thermal'][kind]={}
    for d in(5,10,20):
        arr=np.array([rec(th(kind,d,s,1),th(kind,d,s,-1)) for s in SEEDS]);m=arr.mean(0);se=arr.std(0,ddof=1)/2
        out['thermal'][kind][str(d)]=dict(recovered_pm=m.tolist(),lo_pm=(m-T3*se).tolist(),hi_pm=(m+T3*se).tolist(),gain=(m/d).tolist(),gain_lo=((m-T3*se)/d).tolist(),gain_hi=((m+T3*se)/d).tolist())
        key={'Ti':'Ti%d','joint':'joint%d'}[kind]%d
        if key in C:assert np.abs(m/d-np.array(C[key]['mean'])).max()<1e-12,key   # saved thermal-study gains reproduced
def st(kind,d,sign):
    n='%s%+d.npz'%(kind,sign*d);f=here/'renders'/('static-'+n);return np.load(f if f.exists() else phys/'static'/n)['planes']
S=json.loads((phys/'static'/'gains.json').read_text())['gain']
for kind in('Ti','joint'):
    out['static'][kind]={}
    for d in(5,10,20):
        r=rec(st(kind,d,1),st(kind,d,-1));out['static'][kind][str(d)]=dict(recovered_pm=r,gain=(np.array(r)/d).tolist())
        key='%s%d'%(kind,d)
        if key in S:assert np.abs(np.array(r)/d-np.array(S[key])).max()<1e-12,key
    out['static_3p1nm'][kind]={str(d):out['static'][kind][str(d)]['recovered_pm'][0] for d in(5,10,20)}
# archived static joint scenes at 3.1 nm must match the new static joint renders
worst=0.
for p in sorted((root/'shift-study'/'results').glob('scene*.npz')):
    q=np.load(p);s=tuple(int(v) for v in q['settings'])
    if s[2] and not s[1] and not s[3] and not s[4] and abs(s[0]) in(5,20):worst=max(worst,float(np.abs(st('joint',abs(s[0]),int(np.sign(s[0])))[0]-q['image']).max()))
out['archived_joint_static_max_abs_diff']=worst;assert worst<1e-6,worst
j=out['thermal']['joint'];out['control_joint_within_0p05']={d:[bool(abs(g-1)<=.05) for g in j[d]['gain']] for d in('5','10','20')};out['min_sites_of_16']=min(SITES)
out['render']=json.loads((here/'render.json').read_text())
(here/'simulation.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
    print('saved thermal and static gains reproduced; archived static joint scenes match new renders within %.1e; sites min %d'%(worst,min(SITES)))
    print('gain by thickness   '+''.join('%8.1f'%t for t in NM))
    for kind in('Ti','joint'):
        for d in('5','10','20'):
            g=out['thermal'][kind][d];print('  thermal %-5s %2s pm'%(kind,d)+''.join('%8.3f'%x for x in g['gain']));print('  %18s'%'lo'+''.join('%8.3f'%x for x in g['gain_lo']));print('  %18s'%'hi'+''.join('%8.3f'%x for x in g['gain_hi']))
    for kind in('Ti','joint'):
        for d in('5','10','20'):print('  static  %-5s %2s pm'%(kind,d)+''.join('%8.3f'%x for x in out['static'][kind][d]['gain']))
    print('joint control within 0.05:',out['control_joint_within_0p05'])
