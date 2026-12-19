import numpy as np
from b3.confidence import Confidence as BaseConfidence, features
from b3.model import unpack
from m6.sem_data import sha,write
from strain_maps.fields import calculate,support
from .model import S1,DATA,OUT,THIRD,FIRST,SECOND,ROOT
from .scenes import scene,plan

HEAD=DATA/'confidence.npz'
WEIGHTS=[ROOT/'weights'/name for name in ('metric.npz','residual_B.npz')]+[FIRST,SECOND,THIRD,HEAD]


class Confidence(BaseConfidence):
    def __init__(self):
        verify()
        self.model=unpack(HEAD,26,5)
        with np.load(HEAD) as d:
            if d['model'].item()!=sha(THIRD):
                raise ValueError('Confidence requires matching S1 localization weights')
            self.knots=[(d['x'+str(i)],d['p'+str(i)]) for i in range(5)]
            self.thresholds=d['thresholds']


def hashes():
    return ''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in WEIGHTS)


def verify():
    if hashes()!=(DATA/'weights.sha256').read_text():
        raise ValueError('S1 checkpoint mismatch')


def train():
    from pipeline import cpu
    from b3.train_confidence import corrupt,fit
    cpu(4)
    model=S1()
    rows=[]
    for role,start,count in [('train',930000,10),('cal',940000,3),('check',950000,3)]:
        samples=[]
        for cfg in plan(start,count):
            a,b,g,jump,d=scene(*cfg)
            seed=cfg[0]
            # Openings are already rendered in material coordinates.
            if seed%5 in (2,3):
                b,g,_,loss,blur=corrupt(b,g,seed)
            else:
                loss=blur=np.zeros_like(jump)
            from b3.train_confidence import targets
            q=model(a,b)
            y,ok=targets(q,calculate(g,support(a.shape)),jump,loss,blur)
            samples.append((features(a,b,q,(0,0)),y,ok))
            rows.append(dict(role=role,artifact='loss' if loss.any() else 'blur' if blur.any() else 'none',**d))
        np.savez(DATA/f'quality_{role}.npz',**{k:np.stack(a) for k,a in zip(['x','y','ok'],zip(*samples))},model=sha(THIRD))
        print(role,len(samples),flush=True)
    write(OUT/'quality_scenes.csv',rows)
    fit(DATA,OUT,THIRD,HEAD)
    (DATA/'weights.sha256').write_text(hashes())


if __name__=='__main__':
    train()
