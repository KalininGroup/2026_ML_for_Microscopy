"""Run a local trial, exporting coordinates, truth and code digests for verification."""
import sys, hashlib, json, time, importlib
from pathlib import Path
import numpy as np
import cases
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(model, batch=0):
    predict=importlib.import_module(model).predict
    desc={'code':digest(model+'.py'),'fixtures':digest('cases.py'),'batch':batch,'cases':{}}
    for i,(name,b,k) in enumerate(cases.SPECS):
        trace,xy,visible=cases.make(name,b,k,7201+i+1000*batch)
        trace.flags.writeable=False
        t=time.monotonic()
        yx,valid=predict(trace)
        elapsed=time.monotonic()-t
        assert yx.ndim==3 and yx.shape==(2*b,valid.shape[1],2) and yx.dtype.kind=='f'
        assert valid.shape==yx.shape[:2] and valid.dtype==bool
        assert np.isfinite(yx[valid]).all() and not np.isinf(yx).any()
        assert ((yx[valid]>=0)&(yx[valid]<=255)).all()
        print(name,k,len(yx[0]),visible.sum(),valid.sum(),round(elapsed,3),flush=True)
        desc['cases'][name]=dict(truth=xy.tolist(),present=visible.tolist(),
                yx=np.where(valid[...,None],yx,0).tolist(),valid=valid.tolist(),seconds=elapsed)
    Path(model+str(batch)+'.json').write_text(json.dumps(desc,allow_nan=False))
if __name__=='__main__': run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
