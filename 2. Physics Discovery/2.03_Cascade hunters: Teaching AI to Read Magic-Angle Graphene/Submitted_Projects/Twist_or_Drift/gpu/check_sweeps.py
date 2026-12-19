"""Compare two complete solutions at corresponding nominal filling points."""
from pathlib import Path
import argparse,sys,json
import numpy as np
def compare(ref,out):
    expected=sorted(ref.glob('nu_*.npz')); actual=sorted(out.glob('nu_*.npz'))
    assert expected and actual
    rows=[]
    for f in expected:
        p=out/f.name
        if not p.exists():continue
        with np.load(f,allow_pickle=False) as a,np.load(p,allow_pickle=False) as b:
            assert np.array_equal(a['w'],b['w']) and np.isclose(a['theta'],b['theta'])
            assert json.loads(str(a['params_json']))['thf']==json.loads(str(b['params_json']))['thf']
            row=dict(nu=float(f.stem[3:]),cpu_converged=bool(a['converged']),gpu_converged=bool(b['converged']),
                     cpu_attempt=int(a['attempt']),gpu_attempt=int(b['attempt']),cpu_it=len(a['hist']),gpu_it=len(b['hist']))
            for k in ('Gf','Gloc','nf','mu','sig','dm','nu'):
                row['max_'+k]=float(np.max(np.abs(a[k]-b[k])))
            row['spectral_relative_L2']=float(np.linalg.norm(a['Gloc'].imag-b['Gloc'].imag)/np.linalg.norm(a['Gloc'].imag))
            rows.append(row)
    ok=[r for r in rows if r['cpu_converged'] and r['gpu_converged']]
    report=dict(cpu=len(expected),gpu=len(actual),comparable=len(rows),both_converged=len(ok),
                disagree=[r['nu'] for r in rows if r['cpu_converged']!=r['gpu_converged']],
                trajectories_changed=[r['nu'] for r in rows if r['cpu_it']!=r['gpu_it'] or r['cpu_attempt']!=r['gpu_attempt']],
                max_delta={k:max(r[k] for r in ok) for k in ok[0] if k.startswith('max_') or k=='spectral_relative_L2'})
    return dict(summary=report,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',required=True,type=Path)
    p.add_argument('--gpu',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    res=compare(a.cpu,a.gpu)
    print(res['summary'])
    a.out.write_text(json.dumps(res,indent=2)+'\n')
