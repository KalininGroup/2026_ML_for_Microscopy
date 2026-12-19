"""Manufactured controls only. Never read a study image or prediction."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from outcomes import targets,nearest
from features import fit,use,raw_features
from scipy.spatial.distance import cdist
def check():
 rng=np.random.default_rng(20261215)
 for i in range(160):
    y=rng.integers(10,size=(rng.integers(2,32),2)).astype(float)
    ref=nearest(y)
    d=cdist(y,y);np.fill_diagonal(d,np.inf);u=d==d.min(1,keepdims=True)
    assert sorted(ref.tolist())==np.argwhere(np.triu(u|u.T,1)).tolist()
 y=np.array([[4.,4.],[14.,4.],[28.,4.],[40.,4.]])
 e=np.array([[0,1],[0,2],[2,3]])
 ids=np.tile(np.arange(len(y))[:,None],(1,2))
 A=np.column_stack([y,np.ones(len(y))])
 B=A.copy();B[1,0]+=.5
 r,m=targets('wei',A,B,e,e,y,ids)
 assert r['sites'].all()and r['same'].all()and r['adjacent'].tolist()==[True,False,True]
 assert r['smerr'].tolist()==[.5,0,0]
 bad=ids.copy();bad[0,0]=-1
 assert targets('wei',A,B,e,e,y,bad)[0]['same'].tolist()==[False,False,True]
 link=e.copy();link[0]=[1,0]
 assert not targets('wei',A,B,e,link,y,ids)[0]['same'][0]
 bad=ids.copy();bad[3,1]=-1
 assert targets('wei',A,B,e,e,y,bad)[1]['lost']==1
 absent=np.empty((0,2),int)
 assert len(targets('wei',A,B,absent,absent,y,ids)[0]['same'])==0
 test=raw_features(np.ones((48,48)),y[e])
 assert np.isfinite(test).all()
 yy,xx=np.mgrid[:48,:48];image=sum(np.exp(-((xx-x)**2+(yy-u)**2)/3.)for x,u in y)
 v=raw_features(image,y[e])
 assert v[0,0]>0 and v[0,4]>0 and np.allclose(v,raw_features(image,y[e[:,::-1]]))
 a=np.linspace(-2,2,100).reshape(-1,1)
 m=fit(a,(a[:,0]>0).astype(float),np.ones(100))
 assert np.all(np.diff(use(a,m))>0)
 print('Passed 160 neighbour fixtures and manufactured identity, spacing, empty, missing, swap, constant, peak and regression checks.')
if __name__=='__main__':check()
