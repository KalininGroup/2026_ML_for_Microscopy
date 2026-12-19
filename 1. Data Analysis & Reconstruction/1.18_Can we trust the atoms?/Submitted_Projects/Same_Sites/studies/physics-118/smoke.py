"""Step 1 smoke test. Null scene only (no imposed displacement), so no hypothesis outcome is opened.
Usage: python -I -B smoke.py <archived scene000.npz> <out dir>"""
import sys,json,time,platform
from pathlib import Path
import numpy as np,abtem,ase
from ase import Atoms
A=3.905
SIG={'Sr':0.0887,'Ti':0.0746,'O':0.0963}  # PLACEHOLDER amplitudes in Angstrom, quoted from memory. Not for any reported result.
def cell(nz):
    frac=np.array([[0,0,.25],[.5,.5,.75],[.5,.5,.25],[0,.5,.75],[.5,0,.75]])
    return Atoms('SrTiO3',scaled_positions=frac,cell=[A,A,A],pbc=True).repeat((3,3,nz))
def run(atoms):
    pot=abtem.Potential(atoms,gpts=192,slice_thickness=A/2,projection='finite',parametrization='lobato',exit_planes=16,device='cpu')
    beam=abtem.Probe(energy=200e3,semiangle_cutoff=22,device='cpu');beam.grid.match(pot)
    scan=abtem.GridScan(start=(A,A),end=(2*A,2*A),gpts=(32,32),endpoint=False)
    meas=beam.scan(potential=pot,scan=scan,detectors=abtem.AnnularDetector(inner=60,outer=110),max_batch=32,lazy=False)
    return np.asarray(meas.array,dtype=float),[str(a) for a in meas.axes_metadata]
ref=np.load(sys.argv[1]);out=Path(sys.argv[2]);rec={'abtem':abtem.__version__,'ase':ase.__version__,'numpy':np.__version__,'python':platform.python_version()}
t=time.monotonic();st,ax=run(cell(64));rec['static_s']=round(time.monotonic()-t,2);rec['static_shape']=st.shape;rec['axes']=ax
k=st.shape[0]-8  # planes: optional entrance plane then every 8 cells
rec['v0_max_abs_diff_8_cells']=float(np.abs(st[k].T-ref['image']).max());rec['ref_settings']=ref['settings'].tolist()
rec['static_mean_by_plane']=[float(x.mean()) for x in st]
t=time.monotonic();fp,_=run(abtem.FrozenPhonons(cell(64),num_configs=2,sigmas=SIG,seed=118001));rec['phonon_2cfg_s']=round(time.monotonic()-t,2)
rec['phonon_shape']=fp.shape;rec['phonon_mean_by_plane']=[float(x.mean()) for x in fp.reshape(-1,32,32)[-st.shape[0]:]]
rec['finite']=bool(np.isfinite(fp).all())
np.savez(out/'smoke.npz',static=st,phonon=fp);(out/'smoke.json').write_text(json.dumps(rec,indent=2))
print(json.dumps(rec,indent=2))
