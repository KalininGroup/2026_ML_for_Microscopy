"""Additional independent CPU replay of the ten experimental ParticleLocSeg fields, after lock."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from infer import load_block,block_at
import detector
from scipy import ndimage as ndi
import torch
net,device=detector.detector(ev)
net=net.cpu();torch.set_num_threads(3)
checks=[]
for ds in ['experimental']:
 block=load_block(ds,'unet')
 for i,r in enumerate(records(ds)):
  x=case(r);ref=case(r,'xy')
  for tag,z,gpu in zip(['raw','smooth'],[x,ndi.gaussian_filter(x,1.)],block_at(block,i)):
   y=z.astype('f4');y=np.maximum((y-y.min())/(y.max()-y.min()),0)
   with torch.inference_mode():m=net(torch.tensor(y[None,None],dtype=torch.float32))[0,0].numpy()
   cc,k=ndi.label(m>=.1,np.ones((3,3),bool))
   cpu=np.array([ndi.center_of_mass(m*(cc==j))[::-1]for j in range(1,k+1)]).reshape(-1,2)
   links,q=metrics.match_coordinates(gpu[:,:2],cpu,2.)
   change=metrics.localization_metrics(cpu,ref)['f1']-metrics.localization_metrics(gpu[:,:2],ref)['f1']
   checks.append(dict(image_id=r['image_id'],readout=tag,original_count=len(gpu),cpu_count=k,paired=len(links),max_delta_px=float(q.max())if len(q)else None,f1_delta=change))
table(root/'cpu-audit.csv',checks)
print(len(checks),sum(v['paired']!=v['cpu_count']or v['paired']!=v['original_count']for v in checks),max(v['max_delta_px']for v in checks),max(abs(v['f1_delta'])for v in checks))
