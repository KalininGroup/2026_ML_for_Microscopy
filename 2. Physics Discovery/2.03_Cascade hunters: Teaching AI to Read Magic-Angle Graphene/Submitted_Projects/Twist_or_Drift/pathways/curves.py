"""Numerical spectra in the path-resolution figure, with the published processing."""
import json, argparse
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

def extract(coarse,fine):
    data={}
    e=np.arange(-440,441)*.25
    use=abs(e)<=40
    data['energy']=e[use]
    for k,root in [('base',coarse),('Q',fine)]:
        summary=json.loads((root/'summary.json').read_text())
        for n in (20,28):
            y=[]
            for d in ('U','D'):
                name=f'{k}_{n}_{d}'
                r=summary['records'][name]
                assert r['valid'] and r['recheck'] and r['cpu_error']<5e-9
                with np.load(root/(name+'.npz'),allow_pickle=False) as t:
                    curve=-t['Gloc'].imag.sum(1)/np.pi
                    v=np.maximum(np.interp(e,t['w'],curve),0.)
                    f=gaussian_filter1d(v,6)[use]
                    assert f.sum()>0
                    data[name]=f/f.sum()
                    y.append(data[name])
            tv=.5*abs(y[0]-y[1]).sum()
            key=f'{k}_{n}_tv'
            ref=next(r for r in summary['pairs'] if r['setting']==k and r['tick']==n)
            assert abs(tv-ref['tv'])<1e-12
            data[key]=np.asarray(tv)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--coarse',type=Path,default=Path('direction_restarts'))
    p.add_argument('--fine',type=Path,default=Path('direction_fine'))
    p.add_argument('--output',type=Path,default=Path('curves.npz'))
    a=p.parse_args()
    data=extract(a.coarse,a.fine)
    np.savez_compressed(a.output,**data)
    for k,v in data.items():
        if k.endswith('_tv'):print(k,round(float(v),6))
