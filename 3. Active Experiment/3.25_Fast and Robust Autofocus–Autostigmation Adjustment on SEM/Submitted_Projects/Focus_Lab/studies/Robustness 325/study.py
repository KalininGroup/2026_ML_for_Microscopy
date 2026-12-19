from pathlib import Path
import numpy as np,sys,json,os,csv,hashlib,gzip,itertools,datetime
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).parent.resolve()
L=D.parent/'Reliability 325'
V=D.parent/'Decision 325'
P=Path(os.environ['PACK325'])
K=Path(os.environ['KG_UP'])
N=Path(os.environ['NATIVE_WORK'])
DATA=Path(os.environ['SEM_DATA'])
sys.path[:0]=[str(P/'code'),str(V),str(K),str(D/'deps')]
from common import read,compare,MATS,DATES,cases,load,decode,encode
from signals import VOLS,FOLDS
def sha(f):
    with open(f,'rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def save(name,rows):
    with (D/name).open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def lock():
    for k,h in json.loads((D/'upstream_lock.json').read_text())['hashes'].items():
        assert sha(k)==h,k
def sample(v,n=12,tag=11391):
    a=cases(v)
    return [a[i]for i in np.random.default_rng([tag,int(v[-2:])]).choice(len(a),n,replace=False)]
def table(v):
    with np.load(Path(os.environ['SEM_WORK'])/'cache'/(v+'.npz'))as f:
        h=int(f['h'])
        q=np.arange(-h,h+1)
        return h,dict(grid_shape=(2*h+1,)*3,margin=2,z_vals=q,x_vals=q,y_vals=q,__grid_id=v,**{k:f[k]for k in f.files if k.startswith('measure__')})
def raw(v):
    from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
    gi=GridImages(DATA,v,cache_size=30)
    return GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
def brackets(v):
    h=len(read(v))//2-2
    pts=[s for s in cases(v)if abs(s[0])<h]
    return [pts[i]for i in np.random.default_rng([982,int(v[-2:])]).choice(len(pts),20,replace=False)]
def pair(v):
    from sem_fastgym.oob_synth import GridImages
    gi=GridImages(DATA,v,cache_size=60)
    values=np.stack([[gi.image((p[0]+dz,*p[1:]))[2:386,2:386] for dz in (-1,1)]for p in brackets(v)])
    assert values.shape==(20,2,384,384)
    np.save(D/'pairs'/v,values,allow_pickle=False)
    return v
if __name__=='__main__':
    (D/'pairs').mkdir()
    with ProcessPoolExecutor(4)as pool:
        for i in pool.map(pair,VOLS):print(i,flush=True)

