"""Original baseline and full gate-only H2. No labels."""
import itertools
import numpy as np
from cascade_hunters.baseline import Baseline,prep,STEP,DV
from cascade_hunters._pseudoexp import gate_to_nu

class Controls:
    def __init__(self,mode):
        self.mode=mode
        self.b=Baseline()
        self.names=sorted(self.b.cand)
        self.C=np.stack([self.b.cand[n] for n in self.names])
        self.combos=list(itertools.product(np.arange(-1.6,1.61,.2),np.arange(-.09,.091,.015),np.arange(-.14,.141,.035)))
        assert len(self.combos)==1989
    def predict(self,M,g,bias):
        np.testing.assert_allclose(bias,self.b.bias,atol=1e-5)
        if self.mode=='starter':
            sc=self.b.scores(M,g)
            return max(sc,key=sc.get),dict(merit=sc)
        ix=np.array([np.clip(np.round((gate_to_nu(g,v,DV*(1+r),c)+4)/STEP),0,160)
                     for v,r,c in self.combos],dtype=int)
        lookup=ix+161*np.arange(len(g))
        X=prep(M,self.b.bias)
        x=X-X.mean()
        dots=x.T@self.C
        sums=self.C.sum(1)
        squares=(self.C*self.C).sum(1)
        sc={}
        opt={}
        for j,name in enumerate(self.names):
            numerator=dots[j].ravel()[lookup].sum(1)
            denom=squares[j][ix].sum(1)-sums[j][ix].sum(1)**2/X.size
            z=numerator/(np.sqrt(denom)*np.linalg.norm(x))
            k=int(z.argmax())
            y=self.C[j][:,ix[k]]
            assert abs(np.corrcoef(y.ravel(),X.ravel())[0,1]-z[k])<1e-9
            sc[name]=float(z[k])
            opt[name]=self.combos[k]
        return max(sc,key=sc.get),dict(merit=sc,gate_fit=opt)
