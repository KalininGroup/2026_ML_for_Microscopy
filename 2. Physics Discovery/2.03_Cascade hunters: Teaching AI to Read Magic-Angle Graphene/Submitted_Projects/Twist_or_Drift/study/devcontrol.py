import numpy as np,sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from controls import controls
from sklearn.metrics import roc_auc_score
lib=Library()
for name in sys.argv[1:]:
    d=Path(name)
    kind=json.loads((d/'done.json').read_text())['config']['kind']
    X,Y=[np.load(d/(r+'.npy')) for r in ('survey','target')]
    t=time.perf_counter()
    res=controls(X,Y,np.repeat(np.arange(len(X)),8),lib,kind)
    y=[l['change'] for l in json.loads((d/'label.json').read_text())]
    print(d,round(time.perf_counter()-t,2),{k:round(roc_auc_score(y,x),4) for k,x in res.items()})
    np.savez_compressed(d/'control_scores.npz',**res)
