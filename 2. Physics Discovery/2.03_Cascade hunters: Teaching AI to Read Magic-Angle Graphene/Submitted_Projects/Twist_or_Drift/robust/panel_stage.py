"""Additional geometry training arms. No measured pixels are used here."""
from pathlib import Path
import numpy as np
from functools import lru_cache
import sys,time,argparse,json,datetime,concurrent.futures,subprocess
import worlds
from worlds import ROOT,block,Grid,SEED,TRAIN_N,ACTUAL,digest,Library,save
from predict import SEEDS
sys.path.insert(0,str(ROOT/'holdout'))
from bias_control import geometry

def cols(j,n):
    if j in (0,3):return np.arange(n)
    v=np.rint(np.linspace(0,n-1,80)).astype(int)
    assert len(set(v))==80
    return v

@lru_cache(maxsize=2)
def compact(j):
    p,b,g,nu,S=geometry(j)
    idx=cols(j,len(g))
    return {k:p[k]for k in ('T_K','V_mod','V_cnp','dV')},Grid(b,g[idx]),nu[idx]

def data(a):
    assert a.fov in (1,2)
    worlds.geometry=compact
    t=time.monotonic();lib=Library()
    for r in range(TRAIN_N):
        block(a.root,'train',a.fov,r,lib)
        if r%4==0 or r==127:print(a.fov,r+1,round(time.monotonic()-t,1),flush=True)

def launch(a):
    a.out.mkdir(exist_ok=True,parents=True)
    devices=a.devices.split(',')
    jobs=[(arm,seed) for i,seed in enumerate(SEEDS) for arm in ACTUAL[::1-2*(i%2)]]
    assert len(set(jobs))==8
    def worker(i):
        for arm,seed in jobs[i::len(devices)]:
            p=a.out/f'fov{a.fov}_{arm}_{seed}'
            if p.with_suffix('.json').is_file():
                assert p.with_suffix('.npz').is_file()
                continue
            with p.with_suffix('.log').open('a')as f:
                cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--stage','one','--root',str(a.root),
                     '--out',str(a.out),'--fov',str(a.fov),'--arm',arm,'--seed',str(seed),'--device',devices[i]]
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            print(p,round(json.loads(p.with_suffix('.json').read_text())['elapsed_sec'],1),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker,range(len(devices))))

def source(a,j):
    return a.old if j in (0,3) else a.out

def freeze(a):
    from training import restore
    rec={}
    for j in range(4):
        for arm in ACTUAL:
            for seed in SEEDS:
                p=source(a,j)/f'fov{j}_{arm}_{seed}'
                x=json.loads(p.with_suffix('.json').read_text())
                assert len(x['epochs'])==36 and x['n_train']==128*86 and x['arm']==arm and x['fov']==j and x['seed']==seed
                assert (j not in (1,2)) or x['shape'][1]==80
                net=restore(p,'cpu',x)
                del net
                rec[p.name]=x['model_sha256']
    assert len(rec)==32
    chip=dict(models=rec,protocol=digest(Path(__file__).with_name('PANELS.md').read_bytes()))
    a.record.mkdir(exist_ok=True,parents=True)
    f=a.record/'locked.json'
    if f.exists():
        X=json.loads(f.read_text()); X.pop('utc');assert X==chip
    else:
        chip['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(f,chip)
    print(digest(f.read_bytes()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['data','one','train','freeze'],required=True)
    for k in ('root','old','out','record'):p.add_argument('--'+k,type=Path)
    p.add_argument('--fov',type=int,choices=[1,2]);p.add_argument('--devices',default='1,2')
    p.add_argument('--arm',choices=ACTUAL);p.add_argument('--device');p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    if a.stage=='one':
        from training import training
        a.count=128;a.batch=128;a.epochs=36;a.eager=False
        training(a)
    elif a.stage=='data':data(a)
    elif a.stage=='train':launch(a)
    else:freeze(a)
