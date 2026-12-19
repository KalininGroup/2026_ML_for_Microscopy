"""Shared file identity checks. All study outputs are separate from the archived evidence."""
from pathlib import Path
import os,json,csv,hashlib,datetime,sys,collections,itertools
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['HDF5_PLUGIN_PRELOAD']='::'
import numpy as np
root=Path(__file__).parent.resolve()
ev=Path(os.environ.get('PAIR_EVIDENCE',root.parent/'evidence')).resolve()
ex=ev/'External'
old=ev/'Learned'
out=Path(os.environ.get('PAIR_OUTPUT',root/'outputs')).resolve()
sys.path.insert(0,str(old))
if not __debug__:raise SystemExit('Run with assertions enabled')
def stamp():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(Path(p).read_bytes())
def put(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8')as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda y:y.item())
def tab(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def table(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
def lock():
 m=get(root/'Lock.json')
 for k,h in m['files'].items():assert sha(root/k)==h,k
 for k,h in m['evidence'].items():assert sha(ev/k)==h,k
 return sha(root/'Lock.json')
def records(ds):return [r for r in tab(old/'index.csv') if r['dataset']==ds]
def loadarray(r,k):
 with np.load(ev/r['file'],allow_pickle=False)as data:a=data[k]
 assert hashlib.sha256(a.tobytes()).hexdigest()==r['input_hash'if k=='image'else'reference_hash']
 return a.astype(float)
def block(ds,tag):
 f=old/'results'/ds/(tag+'.npz')
 assert sha(f)==get(old/'results'/'verification.json')['files'][ds+'/'+f.name]
 with np.load(f,allow_pickle=False) as z: return z['p'],z['cuts']
def parts(b,i):
 p,c=b
 return p[c[2*i]:c[2*i+1]],p[c[2*i+1]:c[2*i+2]]
def dirs(suffix):
 return {f.name.lower().split('_'+suffix.lower())[0]:f for f in ex.glob('*'+suffix+'.h5')}
def group(k):return k.rsplit('_',1)[0]
