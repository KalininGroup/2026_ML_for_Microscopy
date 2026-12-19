"""Index the existing challenge archives. Keep all scoring fields out of feature generation."""
import os, sys, json, csv, hashlib
from pathlib import Path
import numpy as np
from features import describe,displacement
here=Path(__file__).resolve().parent
repo=Path(os.environ.get("PM_ARCHIVE",here.parent)).resolve()
src=repo/'identity/inputs/bfo'
cells=repo/'cells'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def get(path):
    return json.loads(path.read_bytes())
def unpack(path):
    with np.load(path,allow_pickle=False) as x:
        return dict(x)
def block(d,field,i,key='cut'):
    return d[field][slice(*d[key][i:i+2])]
def image(d,i):
    return block(d,'values',i).reshape(d['shape'][i])

def indexed(tag):
    pics=unpack(src/'images.npz')
    dat=unpack(src/(tag+'.npz'))
    for i,rec in enumerate(get(src/'index.json')):
        name=rec['image_id']
        sc=31.25 if name=='sm_7_0' else 15.625
        A=block(dat,'raw',i,'r')
        B=block(dat,'sm',i,'b')
        p=unpack(cells/'results'/f'{tag}-{name}.npz')
        yield name,rec['group_id'],sc,image(pics,i),A,B,p

def measurements(tag):
    # Compute the features for every possible fully linked centre *before* selecting any query.
    bank={}
    for name,g,sc,img,A,B,p in indexed(tag):
        ix,d,pixels,joint=describe(img,A,B,p,sc)
        X={**d,**pixels,**joint}
        cols=list(X)
        matrix=np.column_stack(list(X.values()))
        assert len(cols)==matrix.shape[1] and np.isfinite(matrix).all()
        coords=B[p['filtered'][ix],:2]
        for j,k in enumerate(ix):
            bank[name,int(k)]=(g,sc,matrix[j],coords[j])
    assert digest(cells/'results/cells.csv')=='02025848ce78327eb6945eac5b8af3e85036b282b2190f279ba733d9889a58c0'
    with (cells/'results/cells.csv').open(encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['tag']==tag]
    assert len(rows)==5615
    rr=[r for r in rows if int(r['candidate'])]
    assert len(rr)==len(set((r['image'],r['center']) for r in rr))==(4979 if tag=='unet' else 2318)
    arr=[]; loc=[]
    for r in rr:
        g,sc,x,z=bank[r['image'],int(r['center'])]
        assert sc==float(r['scale']) and g==r['group']
        vec=displacement(z[None])[0]*sc
        assert np.allclose(vec,[float(r['smooth_x']),float(r['smooth_y'])],atol=1.e-7,rtol=0.)
        assert abs(np.linalg.norm(vec-[float(r['ref_x']),float(r['ref_y'])])-float(r['smooth_err']))<1.e-7
        arr.append(x);loc.append(z)
    return rr,dict(zip(cols,np.array(arr).T)),np.stack(loc)

def write_table(f,rows):
    with f.open('x',encoding='utf8',newline='') as fd:
        wr=csv.DictWriter(fd,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)

def save(f,d):
    with f.open('x',encoding='utf8',newline='\n') as out:
        json.dump(d,out,allow_nan=False,indent=2,default=lambda v:v.item())
        out.write('\n')
