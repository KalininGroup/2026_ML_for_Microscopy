"""Apply the registered filling test to archived, converged CPU curves without changing the source."""
from pathlib import Path
import argparse, csv, json
import numpy as np


def apply(root, out):
    out.mkdir(exist_ok=True,parents=True)
    records = {}
    for folder in sorted([*root.glob('runs/theta_*'), *root.glob('external/*/theta_*')]):
        if not (folder/'finished.json').exists():
            continue
        meta = json.loads((folder/'finished.json').read_text())
        rows = list(csv.DictReader((folder/'convergence.csv').open()))
        assert len(rows)==41 and meta['T']==11.6
        valid = [r for r in rows if r['converged']=='True']
        offset = np.array([abs(float(r['nu'])-float(r['solver_nu'])) for r in valid])
        use = offset<.0002
        name = 'ipt_%03d_%02d_%02d'%(round(100*meta['theta']),round(10*meta['eps']),round(100*meta['w0w1']))
        assert name not in records
        with np.load(folder/'spectrum.npz',allow_pickle=False) as z:
            np.testing.assert_allclose(z['nu'],[float(r['nu']) for r in valid])
            data = {k:z[k] if k=='w' else z[k][use] for k in ('w','nu','Af','Ac')}
            if (out/(name+'.npz')).exists():
                with np.load(out/(name+'.npz'),allow_pickle=False) as v:
                    for k in data:
                        np.testing.assert_array_equal(v[k],data[k])
            else:
                np.savez_compressed(out/(name+'.npz'),**data)
            info = dict(converged=len(valid), retained=int(use.sum()),failed_to_converge=meta['excluded'],
                        above_tolerance=z['nu'][~use].tolist(),max_abs_filling_error=float(offset.max()))
            records[name]=info
            print(name,info['retained'],info['above_tolerance'])
    (out/'accepted.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cpu105',type=Path)
    a=p.parse_args()
    apply(a.root,a.out)
    if a.cpu105:
        tag=a.out/'ipt_105_60_80.npz'
        if tag.exists():
            assert tag.read_bytes()==a.cpu105.read_bytes()
        else:
            tag.write_bytes(a.cpu105.read_bytes())
