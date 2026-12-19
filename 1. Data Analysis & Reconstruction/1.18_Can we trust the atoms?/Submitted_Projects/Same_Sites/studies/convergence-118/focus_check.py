"""Which way does a positive abTEM defocus move the probe crossover? Vacuum test, CPU, no specimen signal.
One hydrogen atom sits at the cell corner, 8 A from the probe, so the wave travels through near-empty space.
Usage: python -I -B focus_check.py   (pinned abTEM runtime). Writes focus_check.json."""
import json
from pathlib import Path
import numpy as np,abtem
from ase import Atoms
L=11.715;DZ=4.0;N=30                                    # 120 A of near-vacuum in 4 A slices
atoms=Atoms('H',positions=[[0,0,2.]],cell=[L,L,DZ*N],pbc=True)
pot=abtem.Potential(atoms,gpts=192,slice_thickness=DZ,projection='infinite',parametrization='lobato',exit_planes=1)
out={}
for df in(-40.,0.,40.):
    probe=abtem.Probe(energy=200e3,semiangle_cutoff=22,defocus=df);probe.grid.match(pot)
    w=probe.multislice(pot,scan=abtem.CustomScan(np.array([[L/2,L/2]])),lazy=False)
    a=np.asarray(w.array);a=a.reshape(-1,192,192);peak=(np.abs(a)**2).max((1,2))
    depth=np.arange(len(peak))*DZ
    out['%+d'%df]=dict(sharpest_depth_A=float(depth[int(peak.argmax())]),peak_at_entrance=float(peak[0]),peak_max=float(peak.max()))
    print(df,out['%+d'%df],flush=True)
out['abtem']=abtem.__version__
out['reading']='a positive defocus puts the crossover inside the specimen' if out['+40']['sharpest_depth_A']>out['-40']['sharpest_depth_A'] else 'a positive defocus puts the crossover above the entrance surface'
print(out['reading']);Path(__file__).with_name('focus_check.json').write_text(json.dumps(out,indent=1))
