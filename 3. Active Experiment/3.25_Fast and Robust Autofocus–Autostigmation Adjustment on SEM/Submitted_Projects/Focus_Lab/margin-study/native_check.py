"""Audit at cap 25 with the actual raw-image SEMSimulator. No score tables supplied to either policy."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from selection import load,GRID
from efficient import Scope,call,fast
from experiment import conditions,start_list
from learn import fit,partitions,pair
from optics import image_features
from sem_fastgym.simulator import SEMSimulator
from concurrent.futures import ProcessPoolExecutor
class Native(Scope):
 def __init__(self,sim,v,q,h,s,trees,hashed,limit=25):
  super().__init__(q,h,limit,None,None,trace=True)
  self.sim=sim;self.s=s;self.hashed=hashed;self.reg=trees;self.touched=False;self.frames={}
  self.observe(sim.reset(volume_id=v,start=q))
 def observe(self,frame):
  key=self.at(self.pos)
  assert hashlib.sha256(frame.tobytes()).hexdigest()==self.hashed[tuple(x+self.h+2 for x in key)].decode()
  self.frames[self.pos]=(image_features(frame),frame)
 def go(self,x):
  delta=tuple(a-b for a,b in zip(x,self.pos))
  pic,done,info=self.sim.step(*delta)
  assert done==bool(info['left_area'])
  try:super().go(x)
  except Exception:
   assert done
   raise
  assert tuple(self.sim.rel_pos)==x and not done
  self.touched=self.touched or info['out_of_bounds']
  self.observe(pic)
 def val(self):
  f,img=self.frames[self.pos]
  if self.s=='multi':return float(np.logaddexp(f[::4],f[1::4]).mean())
  if self.s=='half':return float(np.logaddexp(f[4],f[5]))
  if self.s=='blur':return float(np.logaddexp(*image_features(cv2.GaussianBlur(img.astype(np.float32),(5,5),0))[:2]))
  return float(np.exp(f[0])+np.exp(f[1]))
 def jump(self,origin):
  a,b,c=origin
  lo=self.frames[(a-1,b,c)][0];hi=self.frames[(a+1,b,c)][0]
  return tuple((-np.rint(self.reg(pair(lo,hi))).astype(int).clip(-3,3)).tolist())
def flag(sim,v,q):
 # Only the relative offset and the bool returned by step are used to choose moves.
 sim.reset(volume_id=v,start=q)
 def edge(x):
  pic,done,info=sim.move_to(*x)
  if done:
   assert info['truncated'] and not info['left_area'] and info['steps']==25
   raise StopIteration
  return info['out_of_bounds']
 def which(j):
  for m in range(2,13,2):
   p=[0,0,0];p[j]=m
   if edge(p):
    p[j]-=1
    return m-2 if edge(p)else m-1
 u=which(0)
 for n in (7,9,11):
  if edge((u-n,0,0)):
   radius=(n-1)//2;break
 edge([a-radius for a in [u,which(1),which(2)]])
 return sim.stop()
def worker(day):
 tr,te=partitions()['day'+day]
 trees=fit(tr);se=load()
 out=[]
 for v in te:
  with np.load(work/'cache'/(v+'.npz'))as f:
   h=int(f['h']);hashes=f['hashes']
  s,steps,_=conditions(v,25,se)
  sim=SEMSimulator(data,volume_id=v,max_steps=25,open_world_margin=2)
  clamp=SEMSimulator(data,volume_id=v,max_steps=25,open_world_margin=None)
  # Explicitly test the repeatability assumption on an unrecorded frame.
  sim.reset(volume_id=v,start=(h,0,0))
  im1,_,in1=sim.step(1,0,0)
  sim.step(-1,0,0);im2,_,in2=sim.step(1,0,0)
  assert in1['out_of_bounds']and in2['out_of_bounds']and np.array_equal(im1,im2)
  starts=start_list(h)
  ids=[0,len(starts)//2,len(starts)-1]+np.random.default_rng(116+int(v[-2:])).choice(np.delete(np.arange(len(starts)),[0,len(starts)//2,len(starts)-1]),3,replace=False).tolist()
  for i in ids:
   q=starts[i]
   for tag,mode in [('search','search'),('hybrid','learn')]:
    ep=Native(sim,v,q,h,s,trees,hashes)
    row=call(ep,fast,mode,steps);result=sim.stop()
    assert row[:3]==list(result.final_offset) and row[3]==result.steps
    if row[6]==0 and row[5]!='exit':
     side=Native(clamp,v,q,h,s,trees,hashes)
     detail=call(side,fast,mode,steps)
     assert ep.path==side.path and row==detail
    out.append(dict(volume=v,index=i,arm=tag,row=row,path=ep.path))
   try:diag=flag(sim,v,q)
   except StopIteration:diag=sim.stop()
   out.append(dict(volume=v,index=i,arm='metadata',row=[*diag.final_offset,diag.steps],outcome=diag.outcome,path=[]))
  print(now(),v,len(ids),flush=True)
 save(work/'native'/(day+'.json'),out)
def match():
 n=0
 for day in days:
  items=json.loads((work/'native'/(day+'.json')).read_bytes())
  for v in {r['volume']for r in items}:
   with np.load(work/'episodes'/(v+'.npz'))as f:
    data=f['results'];reasons=f['reasons'].tolist();arms=f['arms'].tolist();bi=f['budgets'].tolist().index(25)
    for r in items:
     if r['volume']!=v:continue
     x=data[bi,arms.index(r['arm']),r['index']].tolist()
     x[5]=reasons[x[5]]
     assert r['row']==x[:len(r['row'])],(v,r,x)
     if r['arm']=='metadata':
      expect='truncated' if x[5]=='truncated' else 'success' if x[:3]==[0,0,0] else 'wrong_stop'
      assert r['outcome']==expect
     n+=1
 assert n==40*6*3
 print('Native checks passed',n)
if __name__=='__main__':
 from lock import check
 check()
 if 'match' in sys.argv:match()
 else:
  with ProcessPoolExecutor(4)as pool:list(pool.map(worker,days))
