"""Second implementation. Dense distances from supplied detector points, no tree or scorer imports."""
import sys,csv,math,json,os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
root=Path(__file__).parent.resolve()
repo=Path(os.environ.get('CELL_ROOT',root.parent))
src=repo/'identity/inputs/bfo'
def load(name):
    with np.load(src/(name+'.npz'),allow_pickle=False)as v:return dict(v)
def cut(values,key,i,ix='cut'):return values[key][values[ix][i]:values[ix][i+1]]
def center_shift(x):
    return x[0]-.25*(x[1]+x[2]+x[3]+x[4])
def validate(k,x):
    if not math.isclose(float(k),float(x),abs_tol=1.e-9):raise AssertionError((k,x))
with (root/'results/cells.csv').open(encoding='utf8',newline='')as f:
    data={(x['tag'],x['image'],int(x['cell'])):x for x in csv.DictReader(f)}
n=0
ref=load('reference')
for tag in ('unet','starter'):
    points=load(tag)
    matches=load(tag+'-assign')
    for i,rec in enumerate(json.loads((root/'cells.json').read_bytes())):
        y=cut(ref,'values',i)
        a=cut(points,'raw',i,'r')[:,:2]
        b=cut(points,'sm',i,'b')[:,:2]
        lab=cut(matches,'values',i)
        uid=rec['image_id']
        with np.load(root/f'results/{tag}-{uid}.npz',allow_pickle=False)as P:
            links=P['filtered'][:,0]
            assert np.all(np.linalg.norm(a[links>=0]-b[links[links>=0]],axis=1)<=1.000000001)
            assert len(np.unique(links[links>=0]))==(links>=0).sum()
        # Verify the full sets and displacements using the saved centre links and assignments.
        for cell,indices in zip(rec['unit_rows'],rec['vertices'],strict=True):
            row=data[tag,uid,cell];n+=1
            r=indices[4:]+indices[:4]
            truth=center_shift(y[r])*rec['pm']
            validate(row['ref_x'],truth[0]);validate(row['ref_y'],truth[1])
            ix=lab[r,0];jx=lab[r,1]
            c=ix[0]
            if c<0:
                assert row['phase']=='missing_center';continue
            d=cdist(a[[c]],a)[0];d[c]=np.inf
            aa=[c]+np.argsort(d,kind='stable')[:4].tolist()
            ok=sorted(ix.tolist())==sorted(aa)
            assert bool(int(row['raw_ok']))==ok
            validate(row['raw_err'],math.dist(center_shift(a[aa])*rec['pm'],truth))
            bb=links[aa]
            if min(bb)<0:
                assert row['phase']=='no_link';continue
            exact=ok and all(links[l]==t for l,t in zip(ix,jx))
            err=math.dist(center_shift(b[bb])*rec['pm'],truth)
            validate(row['smooth_err'],err)
            correct='wrong_raw_set'if not ok else 'filtered_assignment'if not exact else 'error_over_10'if err>10 else 'usable'
            assert row['phase']==correct
            sq=cdist(b[[bb[0]]],b)[0];sq[bb[0]]=np.inf
            rebuilt=[bb[0]]+np.argsort(sq,kind='stable')[:4].tolist()
            fresh_ok=(jx[0]==bb[0] and sorted(jx.tolist())==sorted(rebuilt))
            assert fresh_ok==bool(int(row['rebuilt_ok']))
            assert (rebuilt[1]!=bb[1])==bool(int(row['smooth_switch']))
            within=exact and sq[bb[1]]>min(sq[bb[1:]])+1.e-10
            changed=within and d[aa[2]]>d[aa[1]]+1.e-10
            assert bool(within)==bool(int(row['switch_within']))
            assert bool(changed)==bool(int(row['strict_switch']))
assert n==len(data)==11230
print('Dense cross-check passed for all',n,'target-detector combinations.')
