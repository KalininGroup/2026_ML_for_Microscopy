"""Paired frozen inference. No reference arrays loaded here."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
import detector as M,starter_fast as starter
import inspect_sites
def append_predictions(container,group,a,b):
 block=container[group]
 for obj in (a,b):
  assert np.isfinite(obj['xy']).all()and np.isfinite(obj['confidence']).all()
  block['p'].append(np.column_stack([obj['xy'],obj['confidence']]))
  block['cuts'].append(block['cuts'][-1]+len(obj['xy']))
def load_block(ds,model):
 with np.load(out/ds/(model+'.npz'),allow_pickle=False)as f:return f['p'],f['cuts']
def block_at(block,i):
 arr,cuts=block
 return (arr[cuts[2*i]:cuts[2*i+1]],arr[cuts[2*i+1]:cuts[2*i+2]])
def dump(c,folder):
 for name,v in c.items():
  np.savez_compressed(folder/(name+'.npz'),p=np.concatenate(v['p']),cuts=np.array(v['cuts'],int))
def compute(ds,net,device):
 folder=out/ds
 folder.mkdir(exist_ok=True,parents=True)
 if (folder/'inference.json').exists():raise FileExistsError('Refusing to overwrite '+ds)
 start=now();tt=time.perf_counter();rr=records(ds)
 batch=16 if ds in ('dev','synthetic','experimental')else 1
 candidates=[];traces=[];clock=[];c={key:dict(p=[],cuts=[0])for key in ('unet','starter')}
 for j in range(0,len(rr),batch):
  before=time.perf_counter()
  items=rr[j:j+batch];imgs=[case(r)for r in items]
  raw=M.maps(net,device,imgs,0.);smooth=M.maps(net,device,imgs,1.)
  for x,h,v,r in zip(imgs,raw,smooth,items):
   f=dict(image_id=r['image_id'])
   for tag,one,two in [('unet',M.locate(h),M.locate(v)),('starter',starter.predict(x,0.,4,.25),starter.predict(x,1.,4,.25))]:
    if tag=='unet':candidates.append(inspect_sites.options(x,one,two,v))
    append_predictions(c,tag,one,two)
    feat=features(x,one,two,h if tag=='unet'else None,v if tag=='unet'else None)
    f.update({tag+'_'+key:float(value)for key,value in feat.items()})
   traces.append(f)
  clock.append(dict(offset=j,count=len(items),seconds=time.perf_counter()-before))
  if j% (batch*25)==0:print(ds,j+len(items),len(rr),round(time.perf_counter()-tt,1),flush=True)
 assert [r['image_id']for r in rr]==[s['image_id']for s in traces]
 np.savez_compressed(folder/'candidates.npz',X=np.concatenate(candidates),ptr=np.cumsum([0]+[len(q)for q in candidates]))
 dump(c,folder);table(folder/'batches.csv',clock)
 put(folder/'features.json',traces)
 save=dict(start=start,finish=now(),seconds=time.perf_counter()-tt,n=len(rr),device=str(device),batch=batch,
           hashes={s:digest(folder/s)for s in ('starter.npz','unet.npz','features.json','candidates.npz')})
 put(folder/'inference.json',save)
 print('inferred',ds,round(save['seconds'],1),flush=True)
if __name__=='__main__':
 check()
 mode=sys.argv[1]
 assert mode in ('dev','test')
 if mode=='test':
  assert digest(out/'model.npz')==get(out/'trained.json')['sha256']
  assert digest(out/'queue-fit.json')==get(out/'trained.json')['queue_sha']
 net,device=M.detector(ev)
 import torch
 for ds in (['dev'] if mode=='dev'else['synthetic','experimental','wei','blur']):
  compute(ds,net,device)
 print('GPU peak allocated bytes',torch.cuda.max_memory_allocated()if torch.cuda.is_available()else None)
