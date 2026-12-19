"""Prespecified development check for the relative mutual margin."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from shared import *
from rank import predict
from outcomes import targets
from methods import ranks

def screen():
    lock=check()
    ds='dev';tag='unet'
    values={}
    for info,(A,B,e,l),(y,ids)in zip(idx(ds),predictions(ds,tag),ground(ds,tag),strict=True):
        valid=(l>=0).all(1);e=e[valid];l=l[valid]
        scores=predict(A,B,e,l,'edge118/'+tag+'/'+ds+'/'+info['image_id'])
        t,_=targets(ds,A,B,e,l,y,ids)
        n=len(e);k=(n+1)//2
        keep=values.setdefault(info['group_id'],np.zeros(6,int))
        keep[0]+=k
        for j,key in enumerate(('mutual','all_check','mutual_swap','margin','combined'),1):
            order=ranks(scores[key],np.array([0,n]))
            keep[j]+=int(t['adjacent'][order<=k].sum())
    a=np.stack(list(values.values()))
    assert len(a)==96
    a=a[a[:,0]>0]
    v=100*(a[:,1:]/a[:,:1]).mean(0)
    return dict(lock=lock,active=len(a),returned=int(a[:,0].sum()),mutual=v[0],confidence=v[1],
        placebo=v[2],union_only=v[3],combined=v[4],diff=v[0]-v[1],eligible=bool(v[0]-v[1]>=3))
if __name__=='__main__':
    d=screen()
    put(out/'development.json',d)
    print(d,flush=True)
