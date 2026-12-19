import os,sys,json
from pathlib import Path
import numpy as np
PANEL='PANEL_NAME'
def centers():
    r,c=np.indices((22,40),dtype=float).reshape(2,-1)
    return np.c_[(r+.5)*64/22-.5,(c+.5)*128/40-.5]
def folds(panel):
    r,c=np.indices((22,40)).reshape(2,-1)
    corner=((r<6)|(r>=16))&((c<10)|(c>=30))
    available=~corner if panel=='dev' else np.ones(880,bool)
    rows=[0,11,22] if panel=='review' else [0,6,16,22]
    step=8 if panel=='review' else 10
    for a,b in zip(rows,rows[1:]):
        for i in range(0,40,step):
            test=(r>=a)&(r<b)&(c>=i)&(c<i+step)
            if panel!='review' and corner[test][0]!=(panel=='confirm'):continue
            yield available&((r<a-3)|(r>=b+3)|(c<i-3)|(c>=i+step+3)),test
def run(model,maps,pl,panel):
    pos=centers()
    result=[]
    features=model.prepare(maps,pos)
    for tr,te in folds(panel):
        assert np.isfinite(pl.ravel()[tr]).all()
        p,w,diag=model.predict(features,pos[tr],pl.ravel()[tr],pos[te])
        result.append(dict(ix=np.where(te)[0].tolist(),pred=p.tolist(),hw=w,**diag))
    return dict(method=model.METHOD,panel=panel,blocks=result)
if __name__=='__main__':
    sys.path.insert(0,str(Path(os.environ.get('HILLCLIMB_SOLUTION','solution.py')).resolve().parent))
    import solution
    d=Path(__file__).resolve().parent/'data'
    with np.load(d/'maps.npz',allow_pickle=False) as m:
        out=run(solution,dict(m),np.load(d/'pl.npy',allow_pickle=False),PANEL)
    Path('output.json').write_text(json.dumps(out,allow_nan=False))
