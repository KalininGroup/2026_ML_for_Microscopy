"""Sensitivity of experimentally accessible broadened spectra across solution histories."""
import argparse,sys,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

def extract(path):
    with np.load(path,allow_pickle=False) as d:
        return bool(d['converged']),d['w'], -d['Gloc'][:,8:].imag.sum(1)/np.pi,-d['Gloc'][:,:8].imag.sum(1)/np.pi

def normalized(x):
    return x/np.sum(np.abs(x))

def compare(src,tgt):
    stats=[];missing=[]
    for f in sorted(src.glob('nu_*.npz')):
        if not (tgt/f.name).is_file():continue
        ok,w,f1,c1=extract(f)
        ok2,w2,f2,c2=extract(tgt/f.name)
        assert np.allclose(w,w2)
        nu=float(f.stem[3:])
        if not (ok and ok2):
            missing.append([nu,bool(ok),bool(ok2)])
            continue
        dw=w[1]-w[0]
        sel=np.abs(w)<=40.
        row={'nu':nu}
        for name,r in [('projected',.15),('total',1.)]:
            a,b=f1+r*c1,f2+r*c2
            for sigma in [0.,1.5]:
                x=gaussian_filter1d(a,sigma/dw)[sel] if sigma else a[sel]
                y=gaussian_filter1d(b,sigma/dw)[sel] if sigma else b[sel]
                key=name+('_broad' if sigma else '_raw')
                row[key+'_tv']=float(np.sum(np.abs(normalized(x)-normalized(y)))*.5)
                row[key+'_rerror']=float(np.linalg.norm(x-y)/np.linalg.norm(x))
        stats.append(row)
    report=dict(n=len(stats),missing=missing)
    for k in stats[0]:
        if k=='nu':continue
        z=np.array([r[k] for r in stats])
        report[k]=dict(median=float(np.median(z)),p95=float(np.quantile(z,.95)),max=float(z.max()),at=stats[z.argmax()]['nu'])
    return dict(summary=report,rows=stats)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--repeat',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    res=compare(a.reference,a.repeat)
    for k,v in res['summary'].items():
        if 'tv' in k or k=='missing':print(k,v)
    a.out.write_text(json.dumps(res,indent=2)+'\n')
