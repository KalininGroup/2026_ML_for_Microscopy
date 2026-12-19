"""Cross-check every Wei U-Net linked pair directly. No tree, rank, margin or scoring modules."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
import os,numpy as np
from scipy.spatial.distance import cdist
base=Path(__file__).parent.resolve()
src=Path(os.environ.get('EDGE_SOURCE',base.parent/'identity'))/'inputs/wei'
def load(key):
    with np.load(src/(key+'.npz'),allow_pickle=False)as f:return {k:f[k]for k in f.files}
def block(a,c,i):return a[c[i]:c[i+1]]
def minimum(y,m):
    a=np.full(len(y),np.inf)
    b=a.copy()
    for lo in range(0,len(y),128):
        d=cdist(y[lo:lo+128],y)
        ids=np.arange(len(d))
        d[ids,lo+ids]=np.inf
        a[lo:lo+len(d)]=d.min(1)
        d[:,~m]=np.inf
        b[lo:lo+len(d)]=d.min(1)
    return a,b
p=load('unet');q=load('reference');z=load('unet-assign')
images=json.loads((src/'index.json').read_bytes())
cases=defaultdict(list)
with (base/'results/wei-unet-pairs.csv').open(encoding='utf-8-sig',newline='')as f:
    for row in csv.DictReader(f):cases[row['id']].append(row)
counts=Counter();seen=0;near=0;order_near=0
for i,r in enumerate(images):
    a=block(p['raw'],p['r'],i)[:,:2]
    b=block(p['sm'],p['b'],i)[:,:2]
    e=block(p['e'],p['cut'],i)
    links=block(p['link'],p['cut'],i)
    y=block(q['values'],q['cut'],i)
    ids=block(z['values'],z['cut'],i)
    assign={int(v):j for j,v in enumerate(ids[:,0]) if v>=0}
    nn,partial=minimum(y,ids[:,0]>=0)
    assert [int(r0['edge'])for r0 in cases[r['image_id']]]==np.flatnonzero((links>=0).all(1)).tolist()
    for row in cases[r['image_id']]:
        seen+=1
        edge=int(row['edge']);s,t=e[edge]
        if s not in assign or t not in assign:
            x1,x2=[set(np.flatnonzero(line<=2))for line in cdist(a[[s,t]],y)]
            why='no_reference'if not (x1 and x2)else 'shared_only'if len(x1|x2)==1 else 'alternative'
        else:
            u,v=assign[s],assign[t]
            d=float(cdist(y[[u]],y[[v]])[0,0])
            nxt=max(nn[u],nn[v])
            if d>nxt:
                why='missing_competitor'if d<=max(partial[u],partial[v])else 'ordering'
                if d<=1.10*nxt and int(row['pixels']):
                    near+=1
                    order_near+=int(why=='ordering')
            elif list(links[edge])!=[ids[u,1],ids[v,1]]:why='identity'
            else:
                h,j=links[edge]
                why='usable'if abs(float(cdist(b[[h]],b[[j]])[0,0])-d)<=.5 else 'spacing'
        assert why==row['reason'],(r['image_id'],edge,why,row['reason'])
        if int(row['pixels']):counts[why]+=1
assert seen==22284 and sum(counts.values())==11162 and near==2093 and order_near==1927
print('Independent dense distance check:',seen,'rows matched,',near,'near ties,',order_near,'near ties with ordering change')
print(dict(counts))
