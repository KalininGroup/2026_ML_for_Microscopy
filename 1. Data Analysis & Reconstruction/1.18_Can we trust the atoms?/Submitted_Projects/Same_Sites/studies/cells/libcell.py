"""Shared file checks. All distances in index space until conversion by field scale."""
from pathlib import Path
import numpy as np
import sys,os,datetime,csv,hashlib,json
if not __debug__:raise SystemExit('Run with assertions enabled.')
here=Path(__file__).parent.resolve()
repo=Path(os.environ.get("CELL_ROOT",here.parent)).resolve()
out=Path(os.environ.get("CELL_OUT",here/'results')).resolve()
base=repo/'identity/inputs/bfo'
sys.path.insert(0,str(repo/'pairs/evidence/Learned'))
def H(f):
    with open(f,'rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def get(f):return json.loads(Path(f).read_bytes())
def now():return datetime.datetime.now().astimezone().isoformat()
def save(f,data):
    with f.open('x',encoding='utf8',newline='\n')as a:
        json.dump(data,a,default=lambda v:v.item(),allow_nan=False,indent=2)
def table(f,rows):
    with f.open('x',encoding='utf8',newline='')as a:
        w=csv.DictWriter(a,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(f):
    with f.open(encoding='utf8',newline='')as a:return list(csv.DictReader(a))
def npz(f):
    with np.load(f,allow_pickle=False)as a:return {k:a[k]for k in a.files}
def part(arr,cut,i):return arr[slice(*cut[i:i+2])]
def block(d,k,j,cut='cut'):return part(d[k],d[cut],j)
def lock():
    rec=get(here/'Lock.json')
    for f,h in rec['analysis'].items():assert H(here/f)==h,f
    for f,h in rec['previous'].items():assert H(repo/f)==h,f
    return H(here/'Lock.json')
def xy_shift(x):return x[...,0,:]-x[...,1:,:].mean(-2)
def norm(x):return np.linalg.norm(x,axis=-1)
