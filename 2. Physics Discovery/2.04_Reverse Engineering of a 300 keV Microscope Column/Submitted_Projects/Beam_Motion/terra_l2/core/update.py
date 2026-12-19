"""A secondary one-step update from the direct-beam boundary. No practice values."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from .pupil import readout,Z0
from .protocol import ROOT,read,save
from .pipeline import validate,report,digest
from .extract import extract
from .inversion import Fit,physical,SIG,lower
BASE=ROOT/'boundary'
def calibration():
    info=read(BASE/'nominal/bias.json')
    u=np.array([r['offset_mm'] for r in info])
    v=np.array([r['bias_mm'] for r in info])
    return float(v.mean()),float(max(.055,v.std(ddof=1)))
def measurement(path):
    a=readout(path)
    # If an exposure used an additional Poisson resampling, double its variance.
    trace=[json.loads(r) for r in (path/'trace.jsonl').read_text().splitlines()[:10]]
    z=a[:,3];sd=a[:,4].copy()
    for i,r in enumerate(trace[1:]):
        if r['counts']!=int(r['electrons']):sd[i]*=np.sqrt(2.)
    wt=sd**-2
    m=np.average(z,weights=wt)
    sc=max(1.,np.sqrt(wt@((z-m)**2)/(len(z)-1)))
    bias,floor=calibration()
    return dict(aperture_mm=float(m-bias),sigma_mm=float(np.hypot(sc/np.sqrt(wt.sum()),floor)),bias_mm=bias,
                calibration_floor_mm=floor,inflation=float(sc),per_frame=a.tolist())
def refresh(path,source,dest):
    n=validate(path)
    dest.mkdir(parents=True,exist_ok=True)
    obs=measurement(path)
    a=np.load(source/'ratio.npz')
    t=a['t'];C=a['C']
    # Remove old direct RMS measurement contributions from the local normal equations.
    # Retain the two-centroid coordinates of those shots. Their fitted edge centres are nuisances.
    raw=[r for r in lower(extract(path)) if r['tag'] in ('empty','direct')]
    assert len(raw)==9 and sorted(r['i'] for r in raw)==list(range(2,11))
    d=Fit(raw)
    J=np.zeros((len(raw),52))
    J[:,d.cols]=d.jac(t[d.cols])[:-d.np][2::3]
    r=d.f(t[d.cols])[:-d.np][2::3]
    w=(1.+(r/2.5)**2)**(-.5)
    precision=np.linalg.inv(C)-(J.T*w**3)@J
    precision=.5*(precision+precision.T)
    assert np.linalg.eigvalsh(precision).min()>0
    b=J.T@(w*r)
    partial=np.linalg.inv(precision);partial=.5*(partial+partial.T)
    x=t+partial@b
    # Profile precision for a separate measured aperture height, in nominal prior units.
    shift=obs['aperture_mm']-physical(x)[-1]
    var=SIG[-1]**2*partial[-1,-1]+obs['sigma_mm']**2
    gain=partial[:,-1]*SIG[-1]/var
    v=x+gain*shift
    posterior=partial-np.outer(gain,gain)*var
    posterior=.5*(posterior+posterior.T)
    if abs(shift)/np.sqrt(var)>5:
        # Outside a useful local linearization, abstain rather than stretching the posterior.
        v=t.copy();posterior=C.copy()
    obs.update(shift_sigma=float(shift/np.sqrt(var)),fallback=bool(abs(shift)/np.sqrt(var)>5),
             original_aperture_mm=float(physical(t)[-1]),without_rms_mm=float(physical(x)[-1]),
             posterior_aperture_mm=float(physical(v)[-1]),base_digest=digest(source/'ratio.json'))
    save(dest/'boundary.json',obs)
    np.savez(dest/'edge.npz',t=v,C=posterior)
    save(dest/'edge.json',report(v,posterior,n))
    print(path.name,'direct boundary',obs['aperture_mm'],obs['sigma_mm'],'before',obs['original_aperture_mm'],
          'without rms',obs['without_rms_mm'],'after',obs['posterior_aperture_mm'],'standardized shift',obs['shift_sigma'],flush=True)
