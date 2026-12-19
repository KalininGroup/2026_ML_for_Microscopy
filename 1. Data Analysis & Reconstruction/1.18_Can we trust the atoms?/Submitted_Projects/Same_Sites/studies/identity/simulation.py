"""Dry run against explicitly artificial columns. No study data opened."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from features import predictors,fit,use,base_cols
from outcomes import targets
from methods import good,apply,ranks
from summarize import byfield,test
rng=np.random.default_rng(42)
xx,yy=np.meshgrid(np.arange(64),np.arange(64))
A=np.array([[9.,6.,.4],[20.,6.,.8],[36.,6.,.5],[53.,6.,.6]])
B=A.copy();B[1,0]-=.75
U=A.copy();V=B.copy()
x=sum(np.exp(-((xx-a)**2+(yy-b)**2)/3.)for a,b,c in A)
e=np.array([[0,1],[1,2],[2,3]])
i,X,m=predictors(x,A,B,e,e,U,V,'fixture')
assert len(i)==3 and (m!=np.arange(3)).all()
assert np.allclose(predictors(3*x+15,A,B,e,e,U,V,'fixture')[1],X,atol=1.e-7)
a,b,c=predictors(x,A,B,e,np.full_like(e,-1),U,V,'fixture')
assert not len(a)and b.shape[1]==X.shape[1]
t,rec=targets('wei',A,B,e,e,A[:,:2],np.tile(np.arange(len(A))[:,None],(1,2)))
assert good(t).tolist()==[False,False,True]
train=good(t).astype(float);w=np.ones(len(X))
M={k:fit(a,train,w)for k,a in [('geometry',X[:,:len(base_cols)]),('single',X[:,:len(base_cols)-2]),('pixels',X)]}
scores=apply(M,dict(X=X,move=m))
cut=np.array([0,3,3])
ranks0={k:ranks(s,cut)for k,s in scores.items()}
d=byfield(ranks0,dict(t,cut=cut),50)
assert d['accepted'].tolist()==[2,0]
g=test(d,['a','b'],list(scores),boot=True)
assert g['empty']==1 and g['active_groups']==1
dummy={'n':np.array([10,10,10,10]),'accepted':np.array([5]*4),'a_usable':np.array([5,2,2,3]),'b_usable':np.array([3,3,3,1]),'c_usable':np.array([2,4,4,1]),'ceiling':np.array([5]*4)}
m=test(dummy,['a','b','b','c'],['a','b','c'],boot=True)
assert abs(m['effect_pp']-20)<1e-8 and m['draws']==10000
print('Artificial 3-pair run, 1 empty field, gain/offset invariance, exact thresholds, derangement and group re-selection passed.')

from mirror import mirror,auc
from features import length_swaps
for n in range(2,21):
 v=length_swaps(rng.random(n))
 assert np.array_equal(np.sort(v),np.arange(n))and (v!=np.arange(n)).all()
assert auc([0,0],[1,1])==1 and auc([1],[1])==.5
line=np.array([[4.,4.],[8.,4.],[12.,4.],[16.,4.]])
assert mirror(line,(32,32))[0][1]==0
assert mirror(line,(32,32),np.array([[10.,4.]]),np.array([-1]))[0][0]==0
assert np.isnan(mirror(line[:2],(32,32))[0]).all()
assert np.isclose(d['uniform_usable'][0],2/3)
print('Known lattice, spurious midpoint, AUC ties, exact random workload and length swaps passed.')
