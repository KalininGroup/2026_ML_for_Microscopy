"""Sequential object/reference replay on the 128×128 challenge grid.
The nominal contrast uncertainty is conditional on an external 10 mrad bound.
All counts are treated as simulation inputs, never as calibrated microscope dose.
"""
from pathlib import Path
import numpy as np
import json,hashlib
from scipy.special import expit
F=np.fft.fftfreq(128)*128
window=.5+.5*np.cos(np.pi*np.clip((np.hypot(F[:,None],F[None,:])-4)/4,0,1))
demod=np.exp(-2j*np.pi*28*np.arange(128)/128)
def scalar(p):
    return p[...,42:85,80:112].mean((-2,-1))-p[...,42:85,16:48].mean((-2,-1))
def harmonic(h):
    return 2/(1/np.maximum(h,1.e-12)).sum(axis=-1)
def stats(tr):
    h=tr[...,:2];c=tr[...,2:]
    v=np.sqrt(h/c);n=h.shape[-2];avg=h.mean(-2);s=h.sum(-2)
    cols=[harmonic(s+(16-n)*rate) for rate in [avg,h[...,-2:,:].mean(-2),h.max(-2),avg+h.std(-2)]]
    lo=v.min((-2,-1))
    cols.extend([harmonic(s),lo,v.max((-2,-1)),harmonic(h).std(-1),c.mean(-2).min(-1),c.mean(-2).max(-1),v.std(-2).min(-1),v.std(-2).max(-1),np.abs(np.diff(h,axis=-2)).mean((-2,-1)),lo<.12,lo<.08])
    return np.stack(cols,axis=-1)
def load():
    f=Path(__file__).with_name('tree.json').read_bytes()
    assert hashlib.sha256(f).hexdigest()=='2308177706e30dd5c181e9ab971de657073649c727e07386301e1ff002c99fe3'
    return json.loads(f)
def predict(history,doc):
    features=stats(np.asarray(history))
    entry=doc[str(len(history))]
    logit=entry['bias']
    for tree in entry['trees']:
        node=tree[0]
        while len(node)==4:
            j,t,left,right=node
            node=tree[left if features[j]<=t else right]
        logit+=node[0]
    return float(expit(logit))
