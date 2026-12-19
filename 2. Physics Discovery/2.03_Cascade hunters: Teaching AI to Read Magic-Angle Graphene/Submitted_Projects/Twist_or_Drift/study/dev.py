"""Inspect exploratory training data only."""
import numpy as np,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from decision import paired_scores,release,LAMBDA_GRID
from sklearn.metrics import roc_auc_score

def compact(out,labels):
    return dict(n=len(labels),auc=round(roc_auc_score(labels,out),4),
        tpr=round((out[labels==1]>0).mean(),4),fpr=round((out[labels==0]>0).mean(),4))

def inspect(folder,P,save=False):
    if not (folder/'done.json').exists():return None
    s,t=[np.load(folder/(r+'_profile.npy'),allow_pickle=False) for r in ('source','target')]
    par=np.repeat(np.arange(len(s)),8)
    raw=paired_scores(s,t,par,P)
    met=json.loads((folder/'label.json').read_text())
    y=np.array([r['change'] for r in met])
    print(folder,'source',np.mean(raw['source_best']==[r['source'] for r in met]),'target',np.mean(raw['target_best']==[r['target'] for r in met]))
    if save:np.savez_compressed(folder/'profile_scores.npz',**raw)
    return raw,y

def main():
    P=Library().labels()
    for arg in sys.argv[1:]:
        data=[z for d in sorted(Path(arg).glob('r*')) if (z:=inspect(d,P,True)) is not None]
        if not data:continue
        raw={k:np.concatenate([x[0][k] for x in data]) for k in data[0][0]}
        y=np.concatenate([x[1] for x in data])
        for method in ('nominal','locked','free','shared','global_angle_delta'):
            print(method,compact(raw[method],y))
        print('lambda/AUC',[(float(lam),compact(release(raw,lam),y)['auc']) for lam in LAMBDA_GRID])
if __name__=='__main__':main()
