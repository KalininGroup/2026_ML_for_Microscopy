"""Reconstruct selected training source hashes independently of fit.py.

Digest exact float32 pixels for each slot before normalisation, in the order
the trainer consumes them. Also check for image reuse in the new experiment.
"""
from common import *
import argparse
from collections import defaultdict


def audit(x,field,labels):
    source_dir=x.root/'train'/('fov%d'%field)
    pairs=sorted({tuple(row[1:]) for row in labels.tolist()})
    assert len(pairs)==15
    keep=[[i for i,row in enumerate(labels) if tuple(row[1:])!=pair] for pair in pairs]
    blocks=defaultdict(list)
    inputs=set();fresh=set()
    for rep in range(TRAIN_N):
        src=source_dir/('r%03d.npy'%rep)
        info=json.loads(src.with_suffix('.json').read_text())
        data=np.load(src,mmap_mode='r',allow_pickle=False)
        assert info['rep']==rep and info['fov']==field and info['sha256']==digest(src.read_bytes())
        assert len(info['jobs'])==len(data)==172
        indices={(arm,k):i for i,(k,arm,renderer) in enumerate(info['jobs']) if renderer=='nearest'}
        assert len(indices)==len(data)
        inputs.update(digest(row.tobytes()) for row in data)
        for arm in ACTUAL:
            for fold,cases in enumerate(keep):
                ix=[indices[arm,k] for k in cases]
                assert all(tuple(labels[info['jobs'][i][0],1:])!=pairs[fold] for i in ix)
                blocks[arm,fold].append(digest(data[ix].tobytes()))
    for rep in range(4):
        z=x.maps/('fov%d/r%03d.npy'%(field,rep))
        data=np.load(z,mmap_mode='r',allow_pickle=False)
        assert digest(z.read_bytes())==json.loads(z.with_suffix('.json').read_text())['sha256']
        fresh.update(digest(row.tobytes()) for row in data)
    assert not inputs&fresh
    out=[]
    for arm,fold in sorted(blocks):
        tag=digest(''.join(blocks[arm,fold]).encode())
        out.append(dict(fov=field,arm=arm,fold=fold,family=pairs[fold],retained=keep[fold],
                        total=len(keep[fold])*TRAIN_N,sha256=tag))
    print(field,'training hashes',len(inputs),'fresh',len(fresh),'intersection',len(inputs&fresh),flush=True)
    return dict(blocks=out,unique_training=len(inputs),unique_test=len(fresh),intersection=0)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','maps','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.out.parent.mkdir(exist_ok=True,parents=True)
    lab=Library().labels()
    save(a.out,{str(f):audit(a,f,lab) for f in (0,3)})
