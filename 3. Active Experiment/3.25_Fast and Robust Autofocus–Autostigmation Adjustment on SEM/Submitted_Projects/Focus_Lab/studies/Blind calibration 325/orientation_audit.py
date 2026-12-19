"""Post hoc on stored real images only. No controller outputs changed. Do maps point consistently?
Use the old training-only map as a comparator, not truth. Use real +X,+Y neighbours at equal x,y
for the whole Z sweep. Avoid symmetric focus test and calibration sharing frames when quoting far-case results."""
from environment import *
from signals import read,VOLS,DATES
import pandas as pd
def vec(x):
    return (x[...,1:17].reshape(*x.shape[:-1],4,4)[...,0::2]-x[...,1:17].reshape(*x.shape[:-1],4,4)[...,1::2]).mean(axis=-2)
def alignment(v):
    a=read(v)[2:-2,2:-2,2:-2,:]
    u=vec(a)
    h=len(u)//2
    m=np.array(json.loads((P/'code/align.json').read_text())['date'][v])
    d=u[1:]-u[:-1]
    # Matrix of two negative finite differences from three one-sided brackets
    J=np.stack([d[:,:-1,:-1]-d[:,1:,:-1],d[:,1:,:-1]-d[:,1:,1:]],axis=-1)
    cue=u[h+1,:-1,:-1]-u[h-1,:-1,:-1]
    orig=cue@m
    c=np.einsum('xyi,zxyij->zxyj',cue,J)
    x,y=np.mgrid[-h:h,-h:h]
    offset=np.stack([x,y],axis=-1)
    near=np.abs(np.arange(-h,h)+.5)==.5
    far=np.abs(np.arange(-h,h)+.5)>=2.5
    agreement=(np.sign((J*m).sum(-2))+1)/2
    def score(p):return (1-np.sign(p*offset))/2
    for cond,sel in [('near_shared',near),('far_disjoint',far)]:
        pick=offset!=0
        yield [v,DATES[v],cond,agreement[sel][:,pick].mean(),score(c[sel])[:,pick].mean(),score(orig)[pick].mean()]
if __name__=='__main__':
    a=pd.DataFrame([p for v in VOLS for p in alignment(v)],columns='v date group map_agreement correct old'.split())
    a.to_csv(D/'orientation.csv',index=False)
    print(a.groupby('group')[['map_agreement','correct','old']].mean())
    print(a.groupby(['date','group']).correct.mean().unstack())

