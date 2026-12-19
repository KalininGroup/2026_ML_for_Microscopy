import json,math,numpy as np
from pathlib import Path
def frames(path):
    path=Path(path)
    for line in (path/'trace.jsonl').read_text().splitlines():
        q=json.loads(line);i=q['i'];m=4096//q['bin']
        with np.load(path/('%04d.npz'%i)) as im:
            ix=im['pix'];w=im['w'].astype(float)
        x=(ix%m+.5-.5*m)*q['px']*1e3
        y=(.5*m-.5-ix//m)*q['px']*1e3
        yield q,x+1j*y,w

def stats(z,w):
    n=sum(w) if len(w)<5 else w.sum()
    if n==0:return 0j,0.
    mean=w@z/n
    return mean,np.sqrt(2*(w@abs(z-mean)**2)/n)
