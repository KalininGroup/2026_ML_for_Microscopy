"""Only recorded images. Verify previous hashes and extract the 16 features again from raw pixels."""
import os,sys,hashlib,json,csv,datetime
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
assert __debug__
home=Path(__file__).resolve().parent
repo=Path(os.environ.get('TRAVEL_ROOT',home.parent)).resolve()
control=repo/'control-study'
margin=repo/'margin-study'
up=repo/'benchmark/screen/evidence/upstream'
sys.path[:0]=[str(margin),str(control),str(up)]
import numpy as np, cv2
from optics import image_features,hashed,GridImages
from learn import partitions,train,pair
from efficient import Scope,call,fast,COLS,AreaExit,Limit
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
    with p.open(newline='',encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def write(p,d):
    with p.open('x',encoding='utf8')as f:json.dump(d,f,indent=2,allow_nan=False)
def table(p,rr):
    with p.open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rr[0]);writer.writeheader();writer.writerows(rr)
meta={r['volume_id']:r for r in rows(control/'volumes.csv')}
vols=sorted(meta)
date={v:r['acquired_date'] for v,r in meta.items()}
days=sorted(set(date.values()))
def half(v):return int(meta[v]['grid_size'])//2
def features(v):return control/'features'/(v+'.npz')
def read(v):
    with np.load(features(v),allow_pickle=False)as f:
        return {tuple(map(int,q)):x for q,x in zip(f['xyz'],f['x'])}
def validate(v):
    source=GridImages(Path(os.environ['SEM_DATA']),v,cache_size=2)
    d=read(v);h=half(v)
    assert len(d)==(2*h+1)**3 and set(d)==set(product(range(-h,h+1),repeat=3))
    with np.load(features(v),allow_pickle=False)as f:
        for q,k in zip(f['xyz'],f['keys']):
            q=tuple(map(int,q))
            pic=source.image(q)
            assert pic.shape==(388,388) and hashed(pic)==k.decode() and np.array_equal(image_features(pic),d[q])
    return dict(v=v,frames=len(d),feature_sha256=sha(features(v)))
if __name__=='__main__':
    from lock import check
    check()
    assert len(vols)==40 and len(days)==7
    with ProcessPoolExecutor(max_workers=5)as pool:checks=list(pool.map(validate,vols))
    total=sum(r['frames']for r in checks)
    assert total==25346
    write(home/'recorded.json',dict(at=now(),total=total,checks=checks))
    print('Recorded images and features verified',total)
