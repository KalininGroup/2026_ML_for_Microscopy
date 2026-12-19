"""Reference-only scoring. Called for development before fitting, and for evaluation only after sealing all scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
def nearest(y):
    # Undirected union of directed nearest-neighbour edges, including ties.
    if len(y)<2:return np.zeros((0,2),int)
    tree=cKDTree(y); d=tree.query(y,k=2)[0][:,1]
    left,right=tree.query_pairs(d.max()+1.e-8,output_type='ndarray').T
    exact=np.linalg.norm(y[left]-y[right],axis=1)
    keep=exact==np.maximum(d[left],d[right])
    return np.stack((left[keep],right[keep]),axis=1)
def targets(ds,A,B,e,link,y,ids):
    z=len(e)
    ref=nearest(y);raw=ids[:,0];sm=ids[:,1]
    rawgood=(raw[ref]>=0).all(1)
    if ds=='bfo':
        allowed=np.all((A[:,:2]>=64)&(A[:,:2]<576),axis=1)
        if len(allowed):rawgood[rawgood.copy()]=allowed[raw[ref[rawgood]]].all(1)
    # Construct lookup by prediction index for the two assigned raw sites.
    inv=np.full(len(A),-1,int)
    valid=np.flatnonzero(raw>=0)
    inv[raw[valid]]=valid
    rp=inv[e]
    sites=(rp>=0).all(1)
    paired=(link>=0).all(1)
    adjacent=np.zeros(z,bool)
    support=np.zeros(z,bool)
    same=np.zeros(z,bool)
    true_len=np.full(z,np.nan)
    drift=np.full(z,np.nan)
    rawerr=np.full(z,np.nan);smerr=np.full(z,np.nan)
    if sites.any():
        i,j=rp[sites].T
        a=np.minimum(i,j);b=np.maximum(i,j)
        keys=ref[:,0]*len(y)+ref[:,1]
        adjacent[sites]=np.isin(a*len(y)+b,keys)
        support[sites]=(sm[rp[sites]]>=0).all(1)
        same[sites]=(sm[rp[sites]]==link[sites]).all(1)&paired[sites]
        true_len[sites]=np.linalg.norm(y[i]-y[j],axis=1)
        rawerr[sites]=np.linalg.norm(A[e[sites,0],:2]-A[e[sites,1],:2],axis=1)-true_len[sites]
        u,v=link[same].T
        smerr[same]=np.linalg.norm(B[u,:2]-B[v,:2],axis=1)-true_len[same]
        drift[same]=np.max(np.linalg.norm(B[link[same],:2]-y[rp[same]],axis=2),axis=1)
    assert np.all(~same|support)
    assert not np.any(same&(drift>2.00000000001))
    stats=dict(ref_edges=len(ref),raw_support=int(rawgood.sum()),lost=int((rawgood&~(sm[ref]>=0).all(1)).sum()),
        raw_proposals=len(e),valid_proposals=int(adjacent.sum()),reachable=int((adjacent&~support).sum()),linked=int(paired.sum()),agreements=int((adjacent&same).sum()))
    return dict(sites=sites,adjacent=adjacent,support=support,same=same,ref=true_len,rawerr=rawerr,smerr=smerr,worst=drift),stats
def gather(ds,tag):
 prev=[r for r in csvrows(root/'history/all-fields.csv')if r['dataset']==ds and r['detector']==tag]
 entries=idx(ds)
 labels=[];counts=[];cuts=[0]
 for i,((A,B,e,link),(y,ids))in enumerate(zip(predictions(ds,tag),ground(ds,tag),strict=True)):
    r,stats=targets(ds,A,B,e,link,y,ids)
    name=entries[i]['image_id'];assert name==prev[i]['image']and entries[i]['group_id']==prev[i]['group']
    for k in ['raw_support','lost','raw_proposals','valid_proposals','linked','reachable','agreements']:
        assert int(prev[i][k])==stats[k],(ds,tag,name,k,prev[i][k],stats[k])
    mask=(link>=0).all(1)
    cuts.append(cuts[-1]+int(mask.sum()))
    rows={k:col[mask]for k,col in r.items()}
    for j,key in enumerate(['raw','smooth']):
        valid=ids[:,j]>=0
        n=len(A if j==0 else B)
        stats[key+'_tp']=int(valid.sum());stats[key+'_fn']=int(len(y)-valid.sum());stats[key+'_fp']=int(n-valid.sum())
        stats[key+'_total_distance_px']=float(np.linalg.norm((A if j==0 else B)[ids[valid,j],:2]-y[valid],axis=1).sum())
    counts.append(stats);labels.append(rows)
 return dict(cut=np.array(cuts),**{k:np.concatenate([r[k]for r in labels])for k in labels[0]}),counts
