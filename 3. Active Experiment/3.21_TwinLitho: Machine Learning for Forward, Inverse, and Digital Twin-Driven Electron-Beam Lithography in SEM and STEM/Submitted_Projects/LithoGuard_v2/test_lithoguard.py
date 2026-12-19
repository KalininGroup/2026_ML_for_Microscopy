import numpy as np
from benchmark_model import Process,TwinLitho,geometry,metrics
from lithoguard import optimize
from dataclasses import replace

def main():
    rng=np.random.default_rng(19); p=Process(dx=2,dy=-1); t=TwinLitho(p)
    a,b=rng.normal(size=(2,80,80))
    assert np.allclose(np.vdot(t.forward(a),b),np.vdot(a,t.adjoint(b)))
    target=geometry('lines',47)
    d=optimize(target,t,steps=12)
    assert d.shape==target.shape and np.isfinite(d).all() and d.min()>=0 and d.max()<=p.cap
    assert metrics(target,target,.5)['IoU']==1
    assert np.allclose(d,optimize(target,t,steps=12))
    print('PASS — adjoint, bounds, finite values, exact metric, determinism')
if __name__=='__main__':main()
