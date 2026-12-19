"""Recount the learned model's errors using the isolated Cartesian ladder."""
from pathlib import Path
import numpy as np
import argparse, json

def run(root, fov, source):
    rows = [r for f in sorted(root.glob(f'confirm_fov{fov}_part*.json')) for r in json.loads(f.read_text())['records'] if r['kind']=='grid']
    assert len(rows)==len({(r['template'],r['family'],r['dose'],r['noise']) for r in rows})=={0:2924,3:1462}[fov]
    orig=json.loads((source/f'learned_fov{fov}.json').read_text())
    mp=orig['per_map']
    byjob={tuple(mp[k][i] for k in ('template','family','dose','noise')):k for i,k in enumerate(mp['learned_class'])}
    assert len(byjob)==len(rows)
    truth={r['template']:tuple(r['truth']) for r in rows}
    assert len(truth)==len(set(truth.values()))==86 and all(tuple(r['truth'])==truth[r['template']] for r in rows)
    comp=[]
    for r in rows:
        key=tuple(r[k] for k in ('template','family','dose','noise'))
        if r['family']=='in-library':continue
        y=r['truth'][0]
        comp.append([abs(x-y)>.03 for x in (r['baseline'][0],r['est'][0],truth[byjob[key]][0])])
    comp=np.asarray(comp)
    t=comp.sum(0)
    for name,value in zip(('baseline','ours','learned'),t):
        assert orig['mismatch'][name]['n']==len(comp)
        assert abs(orig['mismatch'][name]['value']-value/len(comp))<1.e-12
    b,p,l=comp.T
    result=dict(fov=fov,maps=len(rows),mismatches=len(comp),baseline=int(t[0]),physics=int(t[1]),learned=int(t[2]),
                gained=int((l&~p).sum()),lost=int((~l&p).sum()),both_failed=int((l&p).sum()),both_ok=int((~l&~p).sum()))
    assert result['gained']-result['lost']==t[2]-t[1]
    print(result)
    (root/f'check_learned_fov{fov}.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dir',default='results/ladder',type=Path)
    p.add_argument('--source',type=Path)
    p.add_argument('--fov',type=int,nargs='+',default=[0,3])
    a=p.parse_args()
    for f in a.fov:run(a.dir,f,a.source or a.dir)
