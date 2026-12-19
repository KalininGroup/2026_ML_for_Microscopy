from inference import *
import sys,numpy as np,pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
paths,regs=layout(sys.argv[1])
with threadpool_limits(limits=1):
 for i,k in enumerate(['AsCast_Overview_Vilella','Q980_0h_WC_Overview_Nital']):
    tr=sorted(v for v in regs if regs[v]['specimen']!=regs[k]['specimen'])
    B,C=fit(prepare(paths,tr),17)
    bse=image(paths,k,'bse_low')
    se=image(paths,k,'se_low')
    x,(branch,d,s,a,b)=decision(B,bse)
    c=extra(C,x,se)
    gt=label(paths,k)
    z=np.repeat(np.repeat(a.reshape(256,256),4,0),4,1)
    print(k,branch,gt.mean(),[(v,100*((z>v)&~gt).sum()/((z>.5)&~gt).sum(),100*abs((z>v).mean()-gt.mean())) for v in [.35,.5,.65,.9,.95]],bse.min(),bse.max())
    print([100*(q>.5).mean() for q in [a,b,c]])
    np.savez('case%d.npz'%i,bse=bse,se=se,A=mask(a),B=mask(b),C=mask(c),gt=gt)

