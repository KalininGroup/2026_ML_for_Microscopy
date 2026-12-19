"""Choose the four neighbours of every raw point before using any site identities."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from scipy.spatial import cKDTree
import matching
from template import layout
def nearest(x,centers,k):
    assert len(x)>k
    # Refine any tie at the outer boundary by index, always excluding the query row.
    D,J=cKDTree(x).query(x[centers],k=k+2)
    result=[]
    for i,idx in enumerate(centers):
        ix=J[i]
        if D[i,-1]==D[i,-2]:
            ix=np.flatnonzero(norm(x-x[idx])<=D[i,-1]+1.e-9)
        ix=ix[(ix!=idx)&(ix<len(x))]
        result.append(ix[np.lexsort((ix,norm(x[ix]-x[idx])) )[:k]])
    return np.array(result,int).reshape(-1,k)
def compute(A,B):
    a=A[:,:2].astype(float);b=B[:,:2].astype(float)
    ii,_=matching.match(a,b,1.,force=True)
    links=np.full(len(a),-1,int)
    links[ii[:,0]]=ii[:,1]
    ids=np.arange(len(a))
    adj=nearest(a,ids,5)
    raw=np.column_stack((ids,adj[:,:4]))
    filtered=links[raw]
    complete=(filtered>=0).all(1)
    reselect=np.full_like(filtered,-1)
    valid=links>=0
    reselect[valid,0]=links[valid]
    reselect[valid,1:]=nearest(b,links[valid],4)
    gap=norm(a[adj[:,4]]-a)-norm(a[adj[:,3]]-a)
    scores=dict(raw_conf=A[raw,2].min(1),gap=gap)
    for k in ('confidence','drift','motion','centermove','gap_both','central','symmetry'):
        scores[k]=np.zeros(len(ids))
    i=raw[complete];j=filtered[complete]
    scores['confidence'][complete]=np.minimum(A[i,2].min(1),B[j,2].min(1))
    scores['central'][complete]=np.minimum(A[i[:,0],2],B[j[:,0],2])
    scores['drift'][complete]=-norm(xy_shift(a[i])-xy_shift(b[j]))
    scores['motion'][complete]=-norm(a[i]-b[j]).max(1)
    scores['centermove'][complete]=-norm(a[i[:,0]]-b[j[:,0]])
    # Score the filtered neighbourhood including competitors outside the selected set.
    J=nearest(b,j[:,0],5)
    isout=~(J[:,:,None]==j[:,None,1:]).any(2)
    dist=norm(b[J]-b[j[:,0],None,:])
    gap2=np.where(isout,dist,np.inf).min(1)-norm(b[j[:,1:]]-b[j[:,0],None,:]).max(1)
    scores['gap_both'][complete]=np.minimum(gap[complete],gap2)
    # Opposite corners of a regular quadrilateral share a midpoint. No chemistry assumed.
    P=a[i[:,1:]]
    scores['symmetry'][complete]=-np.min([norm((P[:,0]+P[:,k])-P[:,[v for v in range(1,4)if v!=k]].sum(1)) for k in range(1,4)],axis=0)
    assert np.isfinite(np.array(list(scores.values()))).all()
    ia,va,ma=layout(a,adj[:,:4],.40,True)
    narrow_a=layout(a,adj[:,:4],.25,True)[0]
    pooled_a=layout(a,adj[:,:4],.25,False)[0]
    bnear=nearest(b,np.arange(len(b)),5)
    ib,vb,mb=layout(b,bnear[:,:4],.40,True)
    narrow_b=layout(b,bnear[:,:4],.25,True)[0]
    pooled_b=layout(b,bnear[:,:4],.25,False)[0]
    return dict(raw=raw,narrow_a=narrow_a,narrow_b=narrow_b,pooled_a=pooled_a,pooled_b=pooled_b,template_a=ia,template_b=ib,v_a=va,v_b=vb,angular_a=ma,angular_b=mb,nearest_b=bnear,filtered=filtered,reselect=reselect,complete=complete,fifth=adj[:,4],**scores)
def main():
    key=lock()
    out.mkdir(exist_ok=False,parents=True)
    names=get(base/'index.json')
    record={}
    for tag in ('unet','starter'):
        dat=npz(base/(tag+'.npz'))
        for i,d in enumerate(names):
            name=d['image_id']
            A=block(dat,'raw',i,'r');B=block(dat,'sm',i,'b')
            v=compute(A,B)
            e=block(dat,'e',i)
            assert np.array_equal(v['filtered'][:,0][e],block(dat,'link',i))
            f=tag+'-'+name+'.npz'
            np.savez_compressed(out/f,**v)
            record[f]=H(out/f)
    save(out/'seal.json',dict(at=now(),lock=key,predictions=record))
    print(len(record),'prediction tables sealed before target scoring')
if __name__=='__main__':main()
