"""Evaluate the first failed trial on the exact same spectra in both precisions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from refit import *
def main():
    report=json.loads((here/'fits.json').read_text())
    archived=report['fits']['original']
    trace=csvin(here/'original-trace.csv')
    i=archived['accepted'][-1]
    assert i==17 and archived['tail']==40 and float(trace[-1]['loss'])==archived['reported_loss']
    a=np.array(json.loads(trace[i-1]['x'])); b=np.array(json.loads(trace[i]['x']))
    assert np.array_equal(a,archived['x'])
    g=grid()
    D=np.array([q for q in g.offsets()if any(q) and q in g.expected],float)
    center=g.image((0,0,0))
    keep=np.ones_like(synth._spectrum(center),dtype=bool)
    keep[0,0]=False
    R=synth._spectrum(center)[keep]
    P=np.stack([synth._spectrum(g.image(tuple(map(int,q))))[keep] for q in D]).astype(np.float32)
    B=synth._basis(center.shape)[:,keep].astype(np.float32)
    assert g.used==set(g.expected)
    fm=synth._Whittle(P,R,B,D)
    fd=double(P.astype(float),R,B.astype(float),D,-1)
    rows=[]
    for t in (0.,.01,.1,.25,.5,.75,1.):
        x=a+(b-a)*t
        lm,gm=fm(x,-1);ld,gd=fd(x)
        if t==0.:lm0=lm;ld0=ld
        if t in (0.,1.):assert lm==float(trace[i-1+int(t)]['loss'])
        rows.append(dict(fraction=t,mixed_loss=lm,double_loss=ld,mixed_change=lm-lm0,double_change=ld-ld0,
            mixed_slope=float(gm@(b-a)),double_slope=float(gd@(b-a))))
    csvout(here/'line.csv',rows)
    print(rows[0],rows[-1])
if __name__=='__main__':main()
