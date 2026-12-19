"""Post hoc fourth landmark control on independently fitted optical centres.

Uses exactly the old detrending and smoothing settings, check maxima 1:3.
Choose the largest positive-going derivative from half a unit below each
nominal filling up to the associated maximum. Boundary choices are flagged.
No additional filter based on the position or sign at the fourth landmark.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.ndimage import gaussian_filter1d
import json,argparse
from shapes import LIM,digest

def run(folder):
    inp=folder/'report.json';cal=json.loads(inp.read_text())
    values={}
    axis=np.arange(-2700,2701)*.002
    with np.load(folder/'fit.npz',allow_pickle=False) as z:
        nu=z['nu']
        for k,r in cal['score'].items():
            track=r['track'];c=z[track];b=r['base'];s=r['sigma']
            curve=np.interp(axis,nu,c)
            if b=='gaussian':
                trend=gaussian_filter1d(curve,.75/.002,mode='reflect')
            else:
                length=.75/np.sqrt(2*np.log(2.))
                trend=make_smoothing_spline(nu,c,lam=length**4/np.median(np.diff(nu)))(axis)
            y=gaussian_filter1d(curve-trend,s/.002)
            g=gaussian_filter1d(curve-trend,s/.002,order=1)/.002
            results=[]
            for n in range(1,5):
                idx=np.flatnonzero(abs(axis-n)<=LIM+1.e-9)
                p=idx[np.argmax(y[idx])]
                if n<4:assert abs(axis[p]-n-r['hu'][n-1])<1.e-12
                idx=np.flatnonzero((axis>=n-.5)&(axis<=axis[p]))
                h=idx[np.argmax(g[idx])]
                results.append(dict(maximum=float(axis[p]-n),rise=float(axis[h]-n),
                         max_edge=bool(abs(axis[p]-n)>=LIM-.02-1.e-8),
                         rise_edge=bool(g[h]<=0 or axis[h]<=n-.48 or axis[h]>=axis[p]-.02)))
            values[k]=dict(flag=cal['tracks'][track]['flag'],rows=results)
    groups={}
    for arm in ('all','unflagged'):
        sel=[r['rows'] for r in values.values() if arm=='all' or not r['flag']]
        out={'n':len(sel)}
        for name in ('maximum','rise'):
            q=np.array([[s[name] for s in row] for row in sel])
            out[name]=dict(zip(('min','q05','median','q95','max'),np.percentile(q,[0,5,50,95,100],axis=0).tolist()))
            out[name]['n_positive']=(q>0.).sum(0).tolist()
        for name in ('rise_edge','max_edge'):
            out[name]=np.sum([[s[name] for s in row] for row in sel],axis=0).tolist()
        groups[arm]=out
        print(arm,'4: maximum and steepest rise',round(out['maximum']['median'][3],4),round(out['rise']['median'][3],4),
              'bounds',out['max_edge'][3],out['rise_edge'][3])
    output=dict(analysis='Post hoc, all measurements reused',fit=digest(inp),settings=values,groups=groups)
    (folder/'anchors.json').write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    run(p.parse_args().folder)
