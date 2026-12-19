"""Forward passes and data-only features. No labels passed to any function."""
import hashlib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from pathlib import Path
import sys,os
from matching import match
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def detector(ev):
 import torch
 if not __debug__:raise SystemExit('Assertions required')
 torch.use_deterministic_algorithms(True)
 torch.backends.cudnn.benchmark=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_tf32=False
 torch.manual_seed(118)
 torch.set_num_threads(2)
 mod=ev/'ParticleLocSeg'/'models.py'
 w=ev/'weights_localization_model.pth'
 assert digest(w)=='855fc8088acd7bf75bc8ae80a1c5102cf1c5029beb910a98ad3ae1f0ab9d1ac0'
 assert digest(mod)=='18678e7b55f79bf894a58a8f1b7aa364cbe808a00d39431dfb1ca2d6b1a9bb6c'
 import importlib.util
 spec=importlib.util.spec_from_file_location('published',str(mod))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 weights=torch.load(w,map_location='cpu',weights_only=True)['model_state_dict']
 net=module.localization_UNet()
 net.load_state_dict(weights,strict=True)
 assert all(torch.isfinite(q).all()for q in net.parameters())
 device=torch.device('cuda' if torch.cuda.is_available()else 'cpu')
 return net.eval().to(device),device

def normalize(x):
 x=np.asarray(x,np.float32)
 lo,hi=x.min(),x.max()
 if hi==lo:return np.zeros_like(x)
 return np.maximum((x-lo)/(hi-lo),0)
def maps(net,device,images,sigma):
 import torch
 imgs=[]
 for im in images:
  x=np.asarray(im,np.float64)
  if sigma:x=ndi.gaussian_filter(x,sigma,mode='reflect')
  x=normalize(x)
  h,w=x.shape
  imgs.append(np.pad(x,((0,-h%8),(0,-w%8)),mode='reflect'))
 with torch.inference_mode():
  t=torch.from_numpy(np.stack(imgs)[:,None]).to(device)
  q=net(t)[:,0,:h,:w].cpu().numpy()
 if q.shape!=(len(images),h,w)or not np.isfinite(q).all():raise ValueError('invalid heat map')
 return q
def locate(prob):
 # skimage label uses full 8-connectivity. Weighted (row,col) centroids are swapped to (x,y).
 cc,n=ndi.label(prob>=.1,np.ones((3,3),bool))
 if not n:return dict(xy=np.zeros((0,2)),confidence=np.zeros(0),area=np.zeros(0),mass=np.zeros(0))
 yy,xx=np.nonzero(cc);idx=cc[yy,xx]-1
 v=prob[yy,xx].astype(float)
 mass=np.bincount(idx,weights=v,minlength=n)
 strength=np.zeros(n);np.maximum.at(strength,idx,v)
 xy=np.column_stack([np.bincount(idx,weights=i*v,minlength=n)/mass for i in [xx,yy]])
 assert np.isfinite(xy).all()
 return dict(xy=xy,confidence=strength,area=np.bincount(idx,minlength=n),mass=mass)
def edges(p):
 if len(p)<2:return np.empty((0,2),int)
 if len(p)<2400:
  dist=cdist(p,p);np.fill_diagonal(dist,np.inf)
  near=dist==dist.min(axis=1)[:,None]
  return np.argwhere(np.triu(near|near.T,1))
 tree=cKDTree(p)
 nearest=tree.query(p,k=2)[0][:,1]
 pairs=set()
 for i,adj in enumerate(tree.query_ball_point(p,nearest+1.e-9)):
  q=np.asarray([j for j in adj if j!=i],int)
  d=cdist(p[i:i+1],p[q])[0]
  pairs.update(tuple(sorted((i,int(j))))for j in q[d==d.min()])
 return np.array(sorted(pairs),int).reshape(-1,2)
def med(q):return float(np.median(q))if len(q)else 0.
def quant(q,z):return float(np.quantile(q,z))if len(q)else 0.
def features(x,a,b,raw_map=None,sm_map=None):
 p=a['xy'];q=b['xy'];n=len(p);m=len(q)
 links,drift=match(p,q,2.)
 e=edges(p);keep=np.zeros(n,bool);keep[links[:,0]]=True
 surviving=int(keep[e].all(axis=1).sum())
 lo,hi=np.percentile(x,[1,99]);scaled=(x.astype(float)-lo)/max(1.e-12,hi-lo)
 residual=scaled-ndi.gaussian_filter(scaled,1)
 mad=med(np.abs(residual-med(residual)))/.6745
 ca,cb=a['confidence'],b['confidence']
 f=dict(geometry=1-surviving/len(e) if len(e)else 1.,orphan_fraction=1-len(links)/n if n else 1.,
  agreement=2*len(links)/max(n+m,1),relative_gap=abs(n-m)/max(n+m,1),signed_gap=(n-m)/max(n+m,1),noise=mad,
  raw_density=n/x.size,smooth_density=m/x.size,drift_median=med(drift),drift90=quant(drift,.9),
  raw_strength=med(ca),strength=med(cb),raw_weak=quant(ca,.1),weak=quant(cb,.1))
 if raw_map is not None:
  f.update(area_raw=med(a['area']),area_smooth=med(b['area']),mass_raw=med(a['mass']),mass_smooth=med(b['mass']),
     map_change=float(np.abs(raw_map.astype(float)-sm_map).sum()/max(1.e-9,float(raw_map.sum(dtype=float)+sm_map.sum(dtype=float)))))
 assert all(np.isfinite(v)for v in f.values())
 return f
