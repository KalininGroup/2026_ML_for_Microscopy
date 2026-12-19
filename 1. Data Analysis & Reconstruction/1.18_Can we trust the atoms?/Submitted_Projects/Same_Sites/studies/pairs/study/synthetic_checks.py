"""Synthetic-only gate for R logic, fairness and packed decisions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from fixtures import qcs
from predict import one,P,Q
from score import analyze,match_again
from sources import near_pairs

def test_case(A,B,y):
 d=one('unit','unet','fake',A,B)
 yx=match_again(A,B,y,2.)
 return analyze('unit',A,B,d,y,yx,None)
def check():
 report=qcs()
 y1=np.array([[4.,4.],[14.,4.],[40.,4.],[49.,4.],[72.,4.],[80.,4.]])
 x=np.column_stack([y1,np.ones(6)*.8])
 z=x.copy()
 z[:,0]+=[.5,-.5,-.55,.55,0,0]
 r,v=test_case(x,z,y1)
 assert r['pool']==2 and r['harms']==2 and r['n']==1 and r['contract']==1 and r['absolute']==1
 y2=z[:,:2].copy()
 r,v=test_case(x,z,y2)
 assert r['harms']==0 and r['n_improved']==1
 # Dropped endpoint and deliberate false raw proposal.
 r,v=test_case(x,z[:-1],y1)
 assert r['lost']==1 and r['reachable']==1 and r['weighted']==1
 r,v=test_case(x,z[:-1],y1[:-1])
 assert r['weighted']==0 and r['reachable']==0 and r['lost']==0
 r,v=test_case(x,x,y1)
 assert r['pool']==r['harms']==r['n']==r['lost']==r['reachable']==0
 for a in [x,x[:0],x[:1]]:
  for b in [x,x[:0],x[:1]]:
   r,v=test_case(a,b,y1)
   assert r['harms']==0
 r,v=test_case(x,z,y1[2:])
 assert r['n_invalid']==1 and r['contract']==0
 rng=np.random.default_rng(116)
 for i in range(60):
  a=rng.random((55,3))*[20,20,1]
  b=rng.random((43,3))*[20,20,1]
  y=rng.random((61,2))*20.
  r,v=test_case(a,b,y)
  assert max(r[q] for q in P)<=r['p_ceiling'] and max(r[q] for q in Q)<=r['q_ceiling']
 report.update(fixed='empty, corruption, contraction, improvement, dropout, unsupported, no-op',random_dense=60)
 return report
if __name__=='__main__':print(check())
