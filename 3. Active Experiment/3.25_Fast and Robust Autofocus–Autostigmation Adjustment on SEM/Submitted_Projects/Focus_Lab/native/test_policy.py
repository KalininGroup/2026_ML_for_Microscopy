"""Artificial landscapes only. No SEM data or fitted checkpoints."""
import numpy as np
from controller import control
from replay import replay,encode,decode

def fake(d):
    return {'mu':np.zeros(108),'sd':np.ones(108),'W0':np.zeros((108,1)),
            'W1':np.zeros((1,1)),'W2':np.zeros((1,3)),
            'b0':np.zeros(1),'b1':np.zeros(1),'b2':np.array(d)}

def test():
    rng=np.random.default_rng(16)
    a=np.indices((11,)*3)-5
    lens=-np.sum(a*a,axis=0)
    bowl=np.repeat(lens[...,None],19,axis=-1).astype(float)
    noise=rng.standard_normal(bowl.shape)
    checks=0
    for table in (noise,bowl):
        for joint in (False,True):
            for name in ['classical','coarse','lmin','polar','quadratic','learned','augmented','once','random','no_direction']:
                arm=name+('' if joint else '_axis')
                for i in range(120):
                    model=fake(rng.integers(-2,3,size=3))
                    cap=[1,2,4,8,15,25,50][i%7]
                    start=tuple(int(j) for j in rng.integers(-3,4,size=3))
                    r,path=replay(table,start,cap,arm,(model,model),i)
                    assert decode(encode(path))==path
                    assert r['requests']==1+len(path)<=cap
                    pos=np.array(start)
                    for d in path:
                        assert np.max(np.abs(pos))<=5
                        pos+=d
                    assert (r['outcome']=='success')==bool((pos==0).all())
                    assert (r['outcome']=='left_area')==bool(max(abs(pos))>5)
                    assert r['final_error']==sum(abs(pos))
                    checks+=1
    r,path=replay(bowl,(2,-2,1),50,'quadratic',None)
    assert r['outcome']=='success',path
    print(checks,'artificial trajectory checks passed')
if __name__=='__main__':test()

