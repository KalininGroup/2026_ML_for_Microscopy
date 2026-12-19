"""Evaluate the frozen candidate on earlier synthetic fixtures, including an identity failure."""
import os,sys
import numpy as np
from candidate import predict
from stress import assess

if __name__=='__main__':
    sys.path.insert(0,os.environ['OLD'])
    from synthetic import simulate
    from models import P
    for seed in [12401,12402,12403,991124]:
        a,t,v,_=simulate(seed)
        assess(str(seed),a,t,v,predict)
    # First movie in the old challenge.py substitute() test.
    rng=np.random.default_rng(535124)
    y,x=np.indices((256,256))
    def frame(i):
        d=[0,0] if i<24 else [3,2]
        z=rng.normal(0,.04,y.shape)+rng.normal(0,.025,(1,256))
        for a,b in P+d:
            z-=.8*np.exp(-((y-a)**2+(x-b)**2)/54)
        return z.astype('float32')
    a=np.stack([frame(i) for i in range(40)])
    yx,valid=predict(a)
    links=valid[::2]&valid[1::2]
    print('permanent substitution',yx.shape[1],'tracks',links[:12].sum(),'of 24 genuine',links[12:].sum(),'of 16 replacements')
