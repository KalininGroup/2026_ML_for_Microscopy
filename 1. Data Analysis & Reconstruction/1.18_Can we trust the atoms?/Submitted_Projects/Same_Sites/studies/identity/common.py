"""Shared file and field utilities."""
from pathlib import Path
import os,json,hashlib,datetime,csv,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.spatial import cKDTree
root=Path(__file__).parent.resolve()
inputs=root/'inputs'
out=Path(os.environ.get('IDENTITY_OUT',root/'outputs')).resolve()
if not __debug__:raise SystemExit('Enable assertions')
sets=['dev','synthetic','experimental','wei','blur','bfo']
tags=['unet','starter']
def H(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(Path(p).read_bytes())
def put(p,d):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x',encoding='utf8')as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=2,default=lambda z:z.item())
def stamp():return datetime.datetime.now().astimezone().isoformat()
def writecsv(p,r):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x',newline='',encoding='utf8')as f:
    w=csv.DictWriter(f,fieldnames=list(r[0].keys()));w.writeheader();w.writerows(r)
def csvrows(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def npz(p,**d):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('xb')as f:np.savez_compressed(f,**d)
def readnp(p):
 with np.load(p,allow_pickle=False)as v:return {k:v[k]for k in v.files}
def idx(ds):return get(inputs/ds/'index.json')
def locked():
 for p,h in get(root/'Lock.json')['files'].items():assert H(root/p)==h,p
 return H(root/'Lock.json')
def checked(ds,n):
 p=inputs/ds/n
 assert H(p)==get(inputs/'HASHES.json')['files'][ds+'/'+n]
 return p
def slab(d,i,k='cut'):return slice(*d[k][i:i+2])
def scans(ds):
 f=readnp(checked(ds,'images.npz'))
 for i,shape in enumerate(f['shape']):
    yield f['values'][slab(f,i)].reshape(shape).astype(float)
def predictions(ds,tag):
 d=readnp(checked(ds,tag+'.npz'))
 for i in range(len(d['cut'])-1):
    sl=slab(d,i)
    yield d['raw'][slab(d,i,'r')],d['sm'][slab(d,i,'b')],d['e'][sl],d['link'][sl]
def ground(ds,tag):
 ref=readnp(checked(ds,'reference.npz'));a=readnp(checked(ds,tag+'-assign.npz'))
 assert np.array_equal(ref['cut'],a['cut'])
 for i in range(len(a['cut'])-1):
    sl=slab(a,i)
    yield ref['values'][sl].astype(float),a['values'][sl].astype(int)
