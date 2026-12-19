"""Manufactured-only regression tests. No study detector inference."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from geometry import bottleneck,near_pairs,fixtures
from sources import truth
from atoms_challenge.metrics import match_coordinates

def independent_worlds():
 raw=np.array([[4.,4.,.9],[14.,4.,.9]])
 filt=np.array([[6.,4.,.9],[14.,4.,.9]])
 e=near_pairs(raw[:,:2])
 D=bottleneck(raw[:,:2],filt[:,:2],e)[0]
 assert D.tolist()==[2.]
 seen=[]
 for x in (5.,3.):
  ref=np.array([[x,4.],[14.,4.]])
  ids=np.full((2,2),-1)
  for i,q in enumerate([raw,filt]):
   mat,_=match_coordinates(q[:,:2],ref)
   ids[mat[:,1],i]=mat[:,0]
  st,original,miss,*_=truth('unit',raw,filt,e,ref,ids)
  assert original.tolist()==[True]
  seen.append(st['lost'])
 assert seen==[0,1]
 return seen
def qcs():
 out=fixtures()
 out['organizer_loss_counts']=independent_worlds()
 a=np.array([[1.,2.,.98],[13.,2.,.87],[17.,2.,.9]])
 b=np.zeros((0,3))
 y=a[1:,:2].copy()
 ids=np.array([[1,-1],[2,-1]])
 edges=near_pairs(a[:,:2])
 summary,q,miss,_,_=truth('unit',a,b,edges,y,ids)
 assert summary['reachable']==1 and summary['raw_proposals']==2 and q.sum()==1
 assert q.tolist()==miss.tolist()
 assert np.isinf(bottleneck(a[:,:2],b[:,:2],edges)[0]).all()
 assert not len(near_pairs(np.zeros((0,2))))
 return out
if __name__=='__main__':print(qcs())
