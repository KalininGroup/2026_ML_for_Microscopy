"""Numerical agreement of the accelerated search with the direct weighted fit."""
import numpy as np
import pytest
import cascade_hunters as ch
from chid.render import Cascade,gate_to_nu
from chid.fit import prepare, gate_maps, index_maps, score_shifts, table, theory_on_bias

@pytest.mark.parametrize('level', ['easy','medium','hard'])
def test_acceleration(level):
    x=ch.load_pseudo(ch.pseudo_ids('dev',level)[0])
    V,g=x['bias'],x['gate']
    X,W=prepare(x['didv'],V)
    B=1+.1*V/75
    wx=np.ascontiguousarray((W*X*B[:,None]).T)
    ww=np.ascontiguousarray((W*B[:,None]**2).T)
    norm=(W*X*X).sum(0)
    shifts=np.array([[-.8,.7],[1.25,-.9],[.1,.2]])
    maps=np.r_[gate_maps(level)[::21],np.array([[0.,9.5,0.]])]
    for name in ['th1.04_xi10_eps8','th1.10_xi10_eps7']:
        c=Cascade(name,{'res':(2.5,1.25,1.0)})
        idx=index_maps(c,g,maps)
        np.testing.assert_array_equal(idx,np.stack([c.nearest(gate_to_nu(g,*m)) for m in maps]))
        rows=c.rows(c.nu,'res',.15)
        loss,si,mi=score_shifts(V,c.nu,c.w0,c.dw,rows,shifts,idx,wx,ww,norm)
        reference=[]
        for d,h in shifts:
            C=table(X,W,B,theory_on_bias(c,V,'res',.15,d,h))
            reference.append(C[np.arange(len(g))[None,:], idx].sum(1))
        costs=np.array(reference)
        np.testing.assert_allclose(loss,costs.min(),rtol=1.e-10,atol=1.e-9)
        np.testing.assert_allclose(loss,costs[si,mi],rtol=1.e-10,atol=1.e-9)
