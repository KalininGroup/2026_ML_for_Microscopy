"""Dry run on artificial lattices. No experiment images."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import core as C
from core import *
import score,inspect_sites as qs,queues,detector,risk,summarize as agg,infer
import tempfile,contextlib
def trial():
 rng=np.random.default_rng(128)
 # Test known gross edge loss and no credit for a half-restored pair.
 y=np.array([[0.,0.],[8.,0.],[16.,0.],[24.,0.]])
 E=edges(y);q=y[[0,3]]
 st,ra,rb=analyze(y,q,y,E)
 assert st['lost']==3 and qs.recovered([1],ra,rb,E)==(1,1) and qs.recovered([1,2],ra,rb,E)==(3,2)
 assert not len(qs.options(np.zeros((25,25)),dict(xy=y),dict(xy=y),np.zeros((25,25))))
 assert queues.feasible(ra,rb,E,np.array([1,2]))==3
 assert queues.feasible(ra,rb,E,np.array([1,2]),k=1)==1
 # Use 96 synthetic development groups with 12 variants and 94 simulated evaluation fields.
 with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
  dst=Path(tmp);(dst/'out').mkdir()
  paths={};reference=[]
  for ds in ['dev','wei']:
   z=[]
   for i in range(1152 if ds=='dev'else 94):
    g=i//12 if ds=='dev'else (i//11 if i<33 else i)
    ident=dict(dataset=ds,image_id=ds+str(i),group_id=ds+str(g),noise='toy'+str(i%12),material='synthetic',height=32,width=32,nm='.014')
    z.append(ident)
    reference.append(dict(ds=ds,image_id=ident['image_id']))
   paths[ds]=z
  table(dst/'starter-reference.csv',reference)
  def case0(r,field='image'):
   if field=='xy':return np.array([(j,i)for j in range(3,24,7)for i in range(4,24,7)],float)
   x=rng.random((32,32))*.85
   x[4::7,3::7]+=.4
   return x
  def maps(net,device,images,sigma):
   return np.array([np.where(ndi.maximum_filter(x,5)==x,x,0)if not sigma else np.where(ndi.maximum_filter(x,9)==x,x,0)for x in images])
  from scipy import ndimage as ndi
  for module in (C,infer,risk,qs,score,agg,queues):
   module.root=dst;module.out=dst/'out';module.case=case0;module.records=lambda ds:paths[ds]
  put(dst/'lock.json',{})
  detector.maps=maps
  with contextlib.redirect_stdout(io.StringIO()):
   infer.compute('dev',None,'cpu');score.score('dev');risk.train()
   infer.compute('wei',None,'cpu');risk.rank('wei');score.score('wei')
   agg.study('wei');queues.evalq('wei')
  assert get(dst/'out/queue-fit.json')['eligible']
  print('Simulation passed',get(dst/'out/queue-fit.json')['positive'],get(dst/'out/wei/queue-verdict.json')['decision'])
if __name__=='__main__':trial()
