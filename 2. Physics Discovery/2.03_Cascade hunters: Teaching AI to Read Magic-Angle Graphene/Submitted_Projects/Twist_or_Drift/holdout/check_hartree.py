"""Numerically check the capacitive subtraction against the pinned LMF solver."""
import argparse, os, sys, json
from pathlib import Path
import numpy as np


def residuals(folder, solver):
    os.environ['IPT_PARAMS']=str((folder/'params.json').resolve())
    sys.path.insert(0,str(solver/'src'))
    import thf
    cpu=json.loads((folder/'cpu_check.json').read_text())
    assert cpu['max_cpu_difference']<5e-9
    rows=[]
    for f in sorted((folder/'states').glob('nu_*.npz')):
        with np.load(f,allow_pickle=False) as z:
            if not z['converged']:
                continue
            assert np.all(z['terms']=='lmf')
            dm={k:z['dm'] for k in ('up','down')}
            c3,c1,f0=thf.get_nus(dm)
            all_c=thf.mean_field_terms(dm,'up',['lmf'])[:8,:8]
            matrix=thf.WAV*f0+thf.V*(c3+c1)
            fc=8*(float(z['nf'])-.5)
            supplied=thf.WAV*fc+thf.V*(float(z['nu'])-fc)
            rows.append([abs(matrix-all_c[0,0]),np.max(abs(all_c-np.eye(8)*matrix)),
                         abs(fc-f0),abs(c3+c1+f0-float(z['nu'])),abs(matrix-supplied)])
    assert len(rows)==cpu['states']
    a=np.asarray(rows)
    assert a[:,:2].max()<1.e-10
    labels=['direct00_meV','matrix_meV','f_electrons','total_electrons','table_offset_meV']
    return dict(n=len(a),name=folder.name,WAV=thf.WAV,V=thf.V,
                maximum=dict(zip(labels,np.max(a,axis=0).tolist())),median=dict(zip(labels,np.median(a,axis=0).tolist())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--solver',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    out=json.dumps(residuals(a.folder,a.solver),indent=2,allow_nan=False)
    print(out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(out+'\n')
