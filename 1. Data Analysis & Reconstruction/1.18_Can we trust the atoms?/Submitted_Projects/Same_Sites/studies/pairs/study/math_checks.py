"""Known-answer checks on grouped estimates and two Gaussian maxima."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from summarize_pair import test,P,Q
from scipy.optimize import brentq
def checks():
 rows=[]
 for group in range(25):
  for i in range(1+int(group==0)):
   row=dict(group=str(group),n=10,expanding=2,expanded_hits=0,harms=10,p_ceiling=10,q_ceiling=10,reachable=10)
   for k in P+Q+['expected']:row[k]=4
   row.update(contract=6,weighted=5)
   rows.append(row)
 a=test(rows,'P')
 b=test(rows,'Q')
 assert a['groups']==25 and np.allclose([a['effect'],a['lower'],b['effect'],b['lower']],[20,20,1,1])
 null=test([dict(r,n=0,contract=0)for r in rows],'P')
 assert null['effect'] is None
 # Equal continuum peaks with half separation a and post-filter variance v.
 s=1.5
 results=[]
 for a in [1.6,2.1]:
  counts=[]
  for var in (s*s,s*s+1):
   eq=lambda z:a*np.tanh(a*z/var)-z
   x=brentq(eq,1e-8,a+1e-8)if a*a>var else 0.
   grid=np.linspace(-6.,6.,12001)
   y=np.exp(-.5*(grid+a)**2/var)+np.exp(-.5*(grid-a)**2/var)
   peaks=grid[1:-1][(y[1:-1]>y[2:])&(y[1:-1]>y[:-2])]
   assert abs(peaks.max()-x)<.001
   counts.append(len(peaks))
  results.append(counts)
 assert results==[[2,1],[2,2]]
 return dict(gaussian_counts=results,known_primary=20,known_secondary=b['effect'])
if __name__=='__main__':print(checks())
