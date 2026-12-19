from common import *
import pandas as pd,itertools
diag=np.array([p for p in itertools.product((-1,0,1),repeat=3) if sum(a!=0 for a in p)>1])
data=pd.read_csv(D/'diagnosis.csv.gz')
out=[]
for v,sub in data.query("why=='both_peak'").groupby('v'):
    a=read(v);m=len(a)//2
    for pos,block in sub.groupby(['dz','dx','dy']):
        w=a[tuple(np.array(pos)+m)]
        q=diag+np.array(pos)
        x=a[tuple((q+m).T)]
        inside=(abs(q).max(1)<=m-2)
        better=(x[:,17]>w[17])&(x[:,0]>w[0])
        needs=abs(diag).sum(1)
        viable=inside&better
        budget=(25-block.n.to_numpy())[:,None]
        out.append(dict(v=v,z=pos[0],x=pos[1],y=pos[2],n=len(block),recorded=int(max(map(abs,pos))<=m-2),local=int(inside.sum()),up=int(viable.sum()),anyup=int(better.sum()),strict=int(np.any(viable)),all=int(np.any(better)),budget=int(np.any((needs<=budget)&viable,axis=1).sum()),roundtrip=int(np.any((2*needs<=budget)&viable,axis=1).sum())))
r=pd.DataFrame(out)
assert r.n.sum()==3607
r.to_csv(D/'diagonals.csv',index=False)
for a in [r,r.query('recorded==1'),r.query('local==20')]:
    print(len(a),a.n.sum(),'improve both native',a.strict.sum(),(a.n*a.strict).sum(),'including margin',a['all'].sum(),(a.n*a['all']).sum(),'could afford',a.budget.sum(),a.roundtrip.sum())
print(r.nlargest(8,'n').to_string(index=False))

