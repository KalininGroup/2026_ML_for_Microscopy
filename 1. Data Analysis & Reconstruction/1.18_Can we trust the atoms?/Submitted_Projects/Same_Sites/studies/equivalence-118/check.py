"""Cutoff equivalence on the Zhang and Vasudevan series, per PROTOCOL.md. Needs ZHANG118 and VASUDEVAN118.
Usage: python -E -B check.py lock | run"""
import sys,json,hashlib,os,datetime
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path[:0]=[str(ROOT/'repeat-118'),str(ROOT/'pairs'/'evidence'/'Learned')]
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();LOCKED=('PROTOCOL.md','check.py')
def lock():
    p=HERE/'protocol.lock.json';assert not p.exists(),'already locked'
    p.write_text(json.dumps(dict(status='locked before any detection',time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),sha256={n:H(HERE/n) for n in LOCKED}),indent=1)+'\n')
def run():
    L=json.loads((HERE/'protocol.lock.json').read_text())
    for n,h in L['sha256'].items():assert H(HERE/n)==h,n
    import repeat118 as R,starter_fast as S
    out={}
    for name,get,n in(('zhang',R.frames(),500),('vasudevan',R.stack(),25)):
        rows=[]
        for k in range(n):
            x=np.asarray(get(k),float);g=gaussian_filter(x,1.);lo,hi=np.percentile(x,[1,99]);lo2,hi2=np.percentile(g,[1,99]);t=float((lo2+.25*(hi2-lo2)-lo)/max(hi-lo,1e-12))
            first=S.predict(g,0.,4,.25)['xy'];shipped=S.predict(x,1.,4,.25)['xy'];same=None;worst=None
            if 0<=t<=1:
                p=S.predict(x,1.,4,t)['xy'];same=bool(p.shape==first.shape and (len(p)==0 or float(np.abs(p-first).max())<1e-9));worst=None if p.shape!=first.shape else (0. if len(p)==0 else float(np.abs(p-first).max()))
            rows.append(dict(frame=k,t_eq=t,identical=same,max_abs_diff_px=worst,sites_shipped=int(len(shipped)),sites_first=int(len(first))))
        t=np.array([r['t_eq'] for r in rows]);use=[r for r in rows if r['identical'] is not None];same=sum(r['identical'] for r in use)
        out[name]=dict(frames=n,usable=len(use),outside_0_1=n-len(use),identical=same,share=same/max(1,len(use)),holds=bool(len(use)>0 and same/len(use)>=.99),not_identical=[r['frame'] for r in use if not r['identical']],
                       t_eq=dict(median=float(np.median(t)),p5=float(np.percentile(t,5)),p95=float(np.percentile(t,95)),min=float(t.min()),max=float(t.max())),
                       sites_shipped=sum(r['sites_shipped'] for r in rows),sites_first=sum(r['sites_first'] for r in rows),rows=rows)
        o=out[name];print('%s: identical at the equivalent cutoff in %d of %d usable frames (%d outside 0..1); holds: %s; t_eq median %.3f, 5th-95th %.3f-%.3f; sites shipped %d, filtering first %d'%(name,same,len(use),n-len(use),o['holds'],o['t_eq']['median'],o['t_eq']['p5'],o['t_eq']['p95'],o['sites_shipped'],o['sites_first']))
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':dict(lock=lock,run=run)[sys.argv[1]]()
