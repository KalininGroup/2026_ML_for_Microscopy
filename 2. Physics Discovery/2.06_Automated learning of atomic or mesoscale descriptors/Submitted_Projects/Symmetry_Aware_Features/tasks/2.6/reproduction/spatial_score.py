import csv,json,sys
from time import perf_counter
import joblib
import numpy as np
from notebooks import ROOT
from descriptors import Extractor, distance
from lattices import GRID, SHIFT
METHODS=['oracle','textbook','energy','radial','correlation','kmeans','kmeans+rot','pattern','pattern+rot','conditional','conditional+rot']
def records(split):
    for p in sorted((ROOT/'data').glob(f'{split}-*.npz')):
        group=int(p.stem.split('-')[-1])
        with np.load(p) as data:
            for img,spin,k,sign in zip(*(data[key] for key in ['images','spins','k','sign'])):
                yield group,int(k),int(sign),img,spin

def extract(ext,img,spin,m):
    if m=='oracle': return ext.lattice_descriptor(spin,None,'textbook')
    return ext.describe(img,m.split('+')[0],'+' in m)

def fit():
    train=list(records('fit'))
    if len(train)!=136:raise RuntimeError('Incomplete training roster')
    ext=Extractor().fit([r[3] for r in train])
    refs={}
    for m in METHODS:
        feats=np.stack([extract(ext,img,s,m) for _,_,_,img,s in train])
        refs[m]=np.stack([feats[[r[1]==k for r in train]].mean(0) for k in range(17)])
    joblib.dump((ext,refs),ROOT/'models/spatial.joblib')

def score(split):
    ext,refs=joblib.load(ROOT/'models/spatial.joblib')
    rows=[]
    for group,k,sign,img,spin in records(split):
        for m in METHODS:
            tic=perf_counter()
            f=extract(ext,img,spin,m)
            elapsed=perf_counter()-tic
            grid=np.array(SHIFT) if sign else np.arange(17)
            def classify(feat):return int(grid[distance(refs[m][grid],feat).argmin()])
            def sym(im,s):return extract(ext,im,s,m)
            rot=[sym(np.rot90(img,j),np.rot90(spin,j)) for j in (1,2,3)]
            trans=sym(np.roll(img,(13,21),(0,1)),np.roll(spin,(2,3),(0,1)))
            pred=classify(f)
            rows.append(dict(group=group,k=k,sign=sign,method=m,pred=pred,error=int(k!=pred),mae=abs(GRID[k]-GRID[pred]),
                time_ms=1000*elapsed,rot_flips=sum(classify(z)!=pred for z in rot),shift_flip=int(classify(trans)!=pred),
                rot_l1=max(np.abs(z-f).sum() for z in rot),shift_l1=np.abs(trans-f).sum(),
                distances=' '.join(format(v,'.12g') for v in distance(refs[m][grid],f))))
    if len(rows)!=(4 if split=='review' else 8)*25*len(METHODS):raise RuntimeError('Incomplete score roster')
    with (ROOT/'results'/f'spatial-{split}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for m in METHODS:
        print(m,[(sign,sum(r['error'] for r in rows if r['method']==m and r['sign']==sign),round(np.mean([r['mae'] for r in rows if r['method']==m and r['sign']==sign]),4)) for sign in [0,-1,1]],flush=True)

if __name__=='__main__':
    for action in sys.argv[1:]:
        if action=='fit':fit()
        else:score(action)
