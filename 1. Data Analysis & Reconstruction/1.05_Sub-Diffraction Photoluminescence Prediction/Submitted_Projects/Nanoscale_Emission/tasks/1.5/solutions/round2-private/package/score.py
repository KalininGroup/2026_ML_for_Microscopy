from pathlib import Path
import os,json,numpy as np
PANEL='PANEL_NAME'
def measure(out,target,panel):
    assert out['panel']==panel
    cols=5 if panel=='review' else 4
    ids=np.digitize(np.arange(22),[11] if cols==5 else [6,16])[:,None]*cols+np.arange(40)//(40//cols)
    blocks=[i for i in np.unique(ids) if cols==5 or ((i in [0,3,8,11])==(panel=='confirm'))]
    scores={}; errors=[]
    for i,b in zip(blocks,out['blocks'],strict=True):
        assert b['ix']==np.flatnonzero(ids==i).tolist()
        p=np.array(b['pred'],float)
        y=target[ids==i]
        assert p.shape==y.shape and np.isfinite(p).all() and np.isfinite(y).all() and 0<b['hw']<1e6
        e=(p-y)**2
        scores[str(i)]=float(np.sqrt(e.mean()))
        errors.extend(e)
    return dict(score=float(np.sqrt(np.mean(errors))),instances=scores)
if __name__=='__main__':
    y=np.load(Path(__file__).resolve().parent/'data/pl.npy',allow_pickle=False)
    score=measure(json.loads(Path('output.json').read_text()),y,PANEL)
    Path(os.environ.get('HILLCLIMB_RESULT','result.json')).write_text(json.dumps(score,allow_nan=False))
