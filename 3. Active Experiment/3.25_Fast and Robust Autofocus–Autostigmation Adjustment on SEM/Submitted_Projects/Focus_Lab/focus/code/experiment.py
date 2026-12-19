from learn import *
STRESS=[(0,0)]+[(s,r)for s in (2,8,255)for r in (1,2)]

def subset(v):
    starts=cases(v)
    ids=np.random.default_rng(32801+VOLS.index(v)).choice(len(starts),size=16,replace=False)
    return [starts[i]for i in ids]
