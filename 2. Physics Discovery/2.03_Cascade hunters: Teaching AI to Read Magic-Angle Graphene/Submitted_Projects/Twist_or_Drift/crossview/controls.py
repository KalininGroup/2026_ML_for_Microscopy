"""Simulated hold-out comparisons on the two measured geometries."""
from geometry import *
from profile import fit,readout
import concurrent.futures,queue,argparse


def align_batches(h,W,A,Y,T,devices):
    import cupy as cp
    X=np.full_like(T,np.nan);Z=X.copy();codes=np.full((len(X),len(W)),-1,int)
    jobs=queue.Queue()
    step=3
    for i in range(0,len(T),step):jobs.put(slice(i,i+step))
    def card(device):
        with cp.cuda.Device(device):
            pool=cp.get_default_memory_pool()
            pool.set_limit(size=1000*2**20)
            pool.free_all_blocks()
            while True:
                try:ix=jobs.get_nowait()
                except queue.Empty:break
                X[ix],Z[ix],codes[ix],_=A.fit(Y[ix],T[ix],W,cp)
            pool.free_all_blocks()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as p:
        list(p.map(card,devices))
    assert np.isfinite(X).all() and np.isfinite(Z).all() and (codes>=0).all()
    return X,Z,codes


def run(h,lib,mode,dest,maps,devices):
    A=Alignment(h,h.A)
    W=h.masks()
    folder=maps/h.key/mode
    out=dest/h.key/mode
    ids=[]
    for f in sorted(folder.glob('s*.npz')):
        t=time.monotonic()
        target=out/f.with_suffix('.json').name
        sig=hashlib.sha256(f.read_bytes()).hexdigest()
        if target.is_file():
            d=json.loads(target.read_text())
            assert d['input']==sig
            ids+=d['parent']
            continue
        with np.load(f,allow_pickle=False) as rec:z=dict(rec)
        assert z['seed']==SEED and str(z['mode'])==mode
        T=h.transform(z['target'])
        n=len(T)
        preds=within(h,T,W)
        d=dict(geometry=h.describe(W),input=sig,seed=SEED,mode=mode,parent=z['truth'].tolist(),
               wrong=z['alternative_id'].tolist(),target_outside=(~z['target_ok']).sum(1).tolist())
        for data,tag,good in [('observed','partner','source_ok'),('alternative','neighbour','alt_ok')]:
            X,I,idx=align_batches(h,W,A,z[data],T,devices)
            preds[tag]=X;preds[tag+'_identity']=I
            d[tag+'_codes']=idx.tolist()
            L=A.J[idx[:,h.bands]%A.M,h.cols]
            ok=z[good]
            d[tag+'_source_outside']=(~(ok[np.arange(n)[:,None],L]&ok[np.arange(n)[:,None],L+1])).sum(1).tolist()
        preds['fusion']=unit(preds['interpolation']+preds['partner'])
        F,stamp=fit(h,lib,T,W,devices)
        preds['physics'],d['selection']=readout(h,T,W,lib,F)
        preds['oracle'],d['conditional']=readout(h,T,W,lib,F,truth=z['truth'])
        d['summary']=summarize(h,T,preds)
        d['time']=time.monotonic()-t
        d['accelerators']=stamp
        ids+=d['parent']
        save(target,d)
        print(h.key,mode,f.stem,round(d['time'],2),flush=True)
    assert ids==list(range(86))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--maps',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    dev=list(map(int,a.devices.split(',')))
    lib=Library()
    for key in KEYS:
        for mode in ('nearest','linear'):run(Field(key),lib,mode,a.out,a.maps,dev)
