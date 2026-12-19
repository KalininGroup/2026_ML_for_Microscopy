"""Thickness and thermal renders for PREREGISTRATION_118_PHYSICS.md. Physical settings copy shift-study/render.py.
Usage: python -I -B render118.py static <outdir> [scene ...]
       python -I -B render118.py thermal <outdir> <amplitudes.json> <configs_per_block> [scene ...]
Each output holds planes at 8,16,...,64 cells (index 0 = 3.1 nm), already transposed like render.py."""
import sys,json,time,os
# Optional GPU: set GPU118 to the folder holding CuPy. Default stays CPU, as in render.py.
DEV='cpu'
if os.environ.get('GPU118'):
    sys.path.insert(0,os.environ['GPU118']);DEV='gpu'
    _c=os.path.join(os.environ['GPU118'],'nvidia','cu13');os.environ.setdefault('CUDA_PATH',_c);os.environ.setdefault('CUDA_HOME',_c)
    for _b in (os.path.join(_c,'bin'),os.path.join(_c,'bin','x86_64')):
        if os.path.isdir(_b):os.add_dll_directory(_b);os.environ['PATH']=_b+os.pathsep+os.environ['PATH']
from pathlib import Path
import numpy as np,abtem,ase
from ase import Atoms
A=3.905
BOX=int(os.environ.get('BOX118','3'))  # lateral cells. 3 copies render.py; 5 is the gate V4 box with 320 grid points
assert BOX in (3,5)
def save(dest,**kw):
    tmp=dest.with_suffix('.part')
    with tmp.open('wb') as f:np.savez(f,**kw)
    tmp.replace(dest)
SEEDS=(118001,118002,118003,118004)
# name: (Ti shift pm, apical O shift pm, axis)
SCENES={'null':(0,0,0)}
for d in (5,10,20):
    for s in (-1,1):SCENES['Ti%+d'%(s*d)]=(s*d,0,0)
for s in (-1,1):
    SCENES['O%+d'%(s*10)]=(0,s*10,0)
    SCENES['joint%+d'%(s*10)]=(s*10,s*10,0)
    SCENES['opp%+d'%(s*10)]=(s*10,-s*10,0)
    SCENES['Tiy%+d'%(s*10)]=(s*10,0,1)
assert len(SCENES)==15
def cell(ti,o,axis,nz=64):
    frac=np.array([[0,0,.25],[.5,.5,.75],[.5,.5,.25],[0,.5,.75],[.5,0,.75]])
    frac[1,axis]+=ti/(100*A);frac[2,axis]+=o/(100*A)
    u=Atoms('SrTiO3',scaled_positions=frac,cell=[A,A,A],pbc=True)
    u.set_array('site',np.arange(5))
    return u.repeat((BOX,BOX,nz))
def sigmas(amp,atoms):
    """species dict (isotropic) or a 5x3 per-site table tiled over the supercell"""
    if 'site_sigmas_angstrom' in amp:
        t=np.array(amp['site_sigmas_angstrom'],dtype=float);assert t.shape==(5,3)
        return t[atoms.get_array('site')]
    return amp['sigmas_angstrom']
def run(atoms):
    pot=abtem.Potential(atoms,gpts=64*BOX,slice_thickness=A/2,projection='finite',parametrization='lobato',exit_planes=16,device=DEV)
    beam=abtem.Probe(energy=200e3,semiangle_cutoff=22,tilt=(0.,0.),C12=0,phi12=0.,device=DEV);beam.grid.match(pot)
    scan=abtem.GridScan(start=((BOX//2)*A,(BOX//2)*A),end=((BOX//2+1)*A,(BOX//2+1)*A),gpts=(32,32),endpoint=False)
    meas=beam.scan(potential=pot,scan=scan,detectors=abtem.AnnularDetector(inner=60,outer=110),max_batch=32,lazy=False)
    arr=meas.array
    im=np.asarray(arr.get() if hasattr(arr,'get') else arr,dtype=float)
    assert im.shape==(9,32,32) and np.isfinite(im).all()
    return im[1:].transpose(0,2,1)
def main():
    mode,out=sys.argv[1],Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    print(abtem.__version__,ase.__version__,mode,DEV,flush=True)
    if mode=='static':
        names=sys.argv[3:] or list(SCENES)
        for n in names:
            dest=out/(n+'.npz')
            if dest.exists():continue
            t=time.monotonic();im=run(cell(*SCENES[n]))
            save(dest,planes=im,settings=np.array(SCENES[n]));print(n,round(time.monotonic()-t,1),flush=True)
    else:
        amp=json.loads(Path(sys.argv[3]).read_text());k=int(sys.argv[4]);names=sys.argv[5:] or list(SCENES)
        for n in names:
            for seed in [s for s in SEEDS if not os.environ.get('SEEDS118') or str(s) in os.environ['SEEDS118'].split(',')]:
                dest=out/('%s-%d-%d.npz'%(n,seed,k))
                if dest.exists():continue
                t=time.monotonic()
                at=cell(*SCENES[n])
                im=run(abtem.FrozenPhonons(at,num_configs=k,sigmas=sigmas(amp,at),seed=seed))
                save(dest,planes=im,settings=np.array(SCENES[n]),seed=seed,configs=k,sigmas=json.dumps(amp))
                print(n,seed,k,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':main()
