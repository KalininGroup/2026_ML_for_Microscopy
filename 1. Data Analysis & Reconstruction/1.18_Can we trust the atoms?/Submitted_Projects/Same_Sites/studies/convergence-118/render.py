"""Renders for PROTOCOL.md: more phonon configurations, and a defocus series. Pinned abTEM runtime, GPU through GPU118.
The crystal, thermal amplitudes, seeds, optics and detector come from physics-118/render118.py, which is imported unchanged.
run() below copies render118.run and adds one argument, the probe defocus. The gate mode shows the copy is exact at zero.
Usage: python -I -B render.py gate | configs | focus"""
import sys,json,time
from pathlib import Path
here=Path(__file__).resolve().parent;PHYS=here.parent/'physics-118';sys.path.insert(0,str(PHYS))
import render118 as r              # first: it puts CuPy on the path before abTEM loads
import numpy as np,abtem
AMP=json.loads((PHYS/'amplitudes.primary.json').read_text())
FOCUS_NM=(-8,-4,-2,2,4,8)          # zero is the saved physics-118 render
def run(atoms,defocus_A=0.):
    pot=abtem.Potential(atoms,gpts=64*r.BOX,slice_thickness=r.A/2,projection='finite',parametrization='lobato',exit_planes=16,device=r.DEV)
    beam=abtem.Probe(energy=200e3,semiangle_cutoff=22,tilt=(0.,0.),C12=0,phi12=0.,defocus=defocus_A,device=r.DEV);beam.grid.match(pot)
    scan=abtem.GridScan(start=((r.BOX//2)*r.A,(r.BOX//2)*r.A),end=((r.BOX//2+1)*r.A,(r.BOX//2+1)*r.A),gpts=(32,32),endpoint=False)
    meas=beam.scan(potential=pot,scan=scan,detectors=abtem.AnnularDetector(inner=60,outer=110),max_batch=32,lazy=False)
    arr=meas.array;im=np.asarray(arr.get() if hasattr(arr,'get') else arr,dtype=float)
    assert im.shape==(9,32,32) and np.isfinite(im).all()
    return im[1:].transpose(0,2,1)
def thermal(scene,seed,k,defocus_nm=0):
    at=r.cell(*r.SCENES[scene])
    return run(abtem.FrozenPhonons(at,num_configs=k,sigmas=r.sigmas(AMP,at),seed=seed),10.*defocus_nm)
def main():
    mode=sys.argv[1];assert r.BOX==3;print(abtem.__version__,mode,r.DEV,flush=True)
    if mode=='gate':
        t=time.monotonic();new=thermal('Ti+10',118001,8);old=np.load(PHYS/'thermal'/'Ti+10-118001-8.npz')['planes']
        out=dict(scene='Ti+10',seed=118001,configs=8,device=r.DEV,max_abs_diff=float(np.abs(new-old).max()),max_value=float(old.max()),tolerance=1e-6,seconds=round(time.monotonic()-t,1))
        out['passed']=bool(out['max_abs_diff']<=out['tolerance']);print(out,flush=True)
        (here/'gate.json').write_text(json.dumps(out,indent=1));sys.exit(0 if out['passed'] else 1)
    jobs=[]
    if mode=='configs':jobs=[('configs',s,seed,32,0) for s in('Ti+10','Ti-10') for seed in r.SEEDS]
    if mode=='focus':jobs=[('focus',s,seed,8,df) for df in FOCUS_NM for s in('Ti+10','Ti-10','joint+10','joint-10') for seed in r.SEEDS]
    assert jobs
    for folder,s,seed,k,df in jobs:
        d=here/folder;d.mkdir(exist_ok=True);dest=d/(('%s-%d-%d.npz'%(s,seed,k)) if folder=='configs' else ('%s-%d-%d-df%+d.npz'%(s,seed,k,df)))
        if dest.exists():continue
        t=time.monotonic();im=thermal(s,seed,k,df)
        r.save(dest,planes=im,settings=np.array(r.SCENES[s]),seed=seed,configs=k,defocus_nm=df,sigmas=json.dumps(AMP))
        print(dest.name,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
