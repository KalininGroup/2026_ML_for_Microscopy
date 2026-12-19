"""Shared analysis driver. Scoring functions require a verified prediction receipt."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from geometry import near_pairs,bottleneck
from external import crop,guard
from scipy.spatial import cKDTree

def fields(ds,model):
    if ds=='bfo':
        folder=out/'external'
        info=get(folder/'detector.json')
        for r in info['files']:
            p=folder/('points-'+r['id']+'.npz')
            assert sha(p)==r['points']
            with np.load(p,allow_pickle=False) as dat:
                yield r['id'],group(r['id']),dat[model+'0'],dat[model+'1']
    else:
        saved=block(ds,model)
        for i,r in enumerate(records(ds)):
            yield r['image_id'],r['group_id'],*parts(saved,i)

def raw_edges(ds,A):
    e=near_pairs(A[:,:2])
    if ds=='bfo':
        mask=((A[:,:2]>=guard)&(A[:,:2]<crop-guard)).all(1)
        e=e[mask[e].all(1)]
    return e

def labels_ext(name,A,B,origin):
    import matching
    src=out/'external'
    with np.load(src/(name+'.npz'),allow_pickle=False)as data:rc=data['rc']-origin
    y=rc[((rc>=0)&(rc<crop)).all(1)][:,::-1].copy()
    ids=np.full((len(y),2),-1,dtype=np.int32)
    for h,pt in enumerate([A,B]):
        pairs,_=matching.match(pt[:,:2],y,2.,force=True)
        ids[pairs[:,1],h]=pairs[:,0]
    return y,ids

def old_labels(ds,tag):
    folder=old/'results'/ds
    hashes=get(old/'results/verification.json')['files']
    for fn in ['assignments.npz','measurements.csv']:
        assert sha(folder/fn)==hashes[ds+'/'+fn]
    with np.load(folder/'assignments.npz',allow_pickle=False) as dat:
        allids,off=dat['pairs'],dat['offsets']
    meas=tab(folder/'measurements.csv')
    for i,r in enumerate(records(ds)):
        idx=2*i+int(tag=='starter')
        m=meas[idx]
        assert m['image_id']==r['image_id'] and m['detector']==tag
        y=loadarray(r,'xy')
        ids=allids[off[idx]:off[idx+1]]
        assert len(y)==len(ids)
        yield y,ids,m

def truth(ds,A,B,e,y,ids,m=None):
    ref=near_pairs(y)
    aa=ids[:,0]
    bb=ids[:,1]
    raw=(aa[ref]>=0).all(1)
    smooth=(bb[ref]>=0).all(1)
    valid=raw.copy()
    if ds=='bfo':
        # Support opportunities within the same raw-detection window used for selection.
        points=np.flatnonzero(raw)
        interior=((A[:,:2]>=guard)&(A[:,:2]<crop-guard)).all(1)
        valid[points]=interior[aa[ref[points]]].all(1)
    lost=valid&~smooth
    if m is not None:
        assert int(lost.sum())==int(m['lost']) and int(valid.sum())==int(m['raw_edges'])
    inv=np.full(len(A),-1,dtype=np.int32)
    h=np.flatnonzero(aa>=0)
    inv[aa[h]]=h
    rp=inv[e]
    sites=(rp>=0).all(1)
    refset=set(map(tuple,ref))
    original=np.array([ok and tuple(sorted(pair))in refset for ok,pair in zip(sites,rp)],bool)
    missing=np.zeros(len(e),bool)
    missing[original]=(bb[rp[original]]<0).any(1)
    assert missing.sum()<=lost.sum()
    return dict(raw_support=int(valid.sum()),lost=int(lost.sum()),raw_proposals=len(e),
                valid_proposals=int(original.sum()),reachable=int(missing.sum())),original,missing,rp,sites
