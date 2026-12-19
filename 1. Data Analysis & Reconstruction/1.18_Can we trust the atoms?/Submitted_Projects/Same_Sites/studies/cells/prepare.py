"""Recover the supplied cell membership by exact coordinate identity. No predictions loaded."""
from pathlib import Path
import numpy as np,h5py,json,hashlib,sys,csv
def sha(f):
    with open(f,'rb')as data:return hashlib.file_digest(data,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def build(ext,identity,target):
    ix=identity/'inputs/bfo'
    records=load(ix/'index.json')
    with np.load(ix/'reference.npz',allow_pickle=False)as f:
        labels=f['values'];cut=f['cut']
    assert len(records)==13 and all(d['image_id']!='sm_0_0'for d in records)
    lookup={f.name.lower():f for f in ext.glob('*.h5')}
    folders=[]
    for i,rec in enumerate(records):
        name=rec['image_id']
        image=lookup[name+'_haadf.h5'];cells=lookup[name+'_ucparameterization.h5']
        with h5py.File(image,'r')as f:
            shape=np.array(f['MainImage'].shape)
            offset=shape//2-320
            scale=f['Scale'][()].ravel()
            unit=float(f['Units(m)'][()].item())
            assert np.allclose(f['ScanSize'][()].ravel(),scale*shape[::-1])
            assert len(scale)==2 and scale[0]==scale[1] and np.isfinite(scale).all()and scale.min()>0 and unit==1e-9
            pm=float(scale[0]*unit*1.e12)
        with h5py.File(cells,'r')as f:
            slots=f['xy_atms'][()].transpose(2,1,0) # cell, slot, (row,col)
            ids=f['atmindex'][()].T
            reported=f['Pxy'][()].T
            residual=float(np.max(np.abs(slots[:,4]-slots[:,:4].mean(1)+reported)))
            assert residual<1e-8,(name,residual)
        assert np.isfinite(slots).all()and np.all(ids==ids.astype(int))
        ids=ids.astype(int)
        assert slots.shape[1:]==(5,2)and ids.shape==slots.shape[:2]
        rc=slots-offset-1
        table=labels[slice(*cut[i:i+2])]
        pos={tuple(a):j for j,a in enumerate(table)}
        assert len(pos)==len(table)
        loc=np.all((rc>=0)&(rc<640),axis=2)
        filled=np.full(ids.shape,-1,int)
        filled[loc]=np.array([pos[tuple(p[::-1])]for p in rc[loc]])
        assert np.array_equal(np.unique(filled[loc]),np.arange(len(table)))
        id_map={}
        for node,tag in zip(filled[loc],ids[loc],strict=True):
            assert id_map.setdefault(int(node),int(tag))==int(tag)
        assert len(set(id_map.values()))==len(table)
        inside=np.all((rc>=64)&(rc<576),axis=2)
        which=np.flatnonzero(inside.all(1))
        vertex=filled[which]
        assert len(which)>0 and (vertex>=0).all()
        unique_centers=len(set(vertex[:,4]))
        dual=len(set(vertex[:,:4].flatten())&set(vertex[:,4]))
        bad=int((np.diff(np.sort(vertex,axis=1),axis=1)==0).any(1).sum())
        poly=table[vertex[:,:4]];pt=table[vertex[:,4]]
        a=np.roll(poly,-1,axis=1)-poly
        b=pt[:,None,:]-poly
        cross=a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
        convex=(cross>0).all(1)|(cross<0).all(1)
        print(name,round(pm,6),len(which),unique_centers,dual,bad,int((~convex).sum()),flush=True)
        folders.append(dict(image_id=name,group=rec['group_id'],shape=shape.tolist(),pm=pm,
            Pxy_max_abs_residual=residual,source_image=image.name,source_parameters=cells.name,hashes=[sha(image),sha(cells)],
            unit_rows=which.tolist(),vertices=vertex.tolist(),inside=convex.astype(int).tolist(),
            centers_in_window=int(inside[:,4].sum()),dual=dual,duplicates=len(which)-unique_centers,bad=bad))
    target.write_bytes((json.dumps(folders,separators=(',',':'))+'\n').encode())
if __name__=='__main__':build(*(Path(k)for k in sys.argv[1:]))
