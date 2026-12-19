"""Post-hoc check, using only existing detections and labels. Python 3.12, numpy, scipy.
Run from anywhere. By default looks beside this folder for study/ and evidence/.
Optional positional arguments are the study folder and a matching prepared evidence folder.
"""
from pathlib import Path
import sys, csv, hashlib, json, itertools, collections
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
here=Path(__file__).parent.resolve()
study=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'study'
ev=Path(sys.argv[2]) if len(sys.argv)>2 else here.parent/'evidence'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def table(p,rr):
    with p.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rr[0]))
        wr.writeheader()
        wr.writerows(rr)
def nn(y):
    d=cdist(y,y)
    np.fill_diagonal(d,np.inf)
    near=d==d.min(axis=1,keepdims=True)
    return np.argwhere(np.triu(near|near.T,1))
def maximum(adj):
    if adj.shape[1]==0:return np.full(len(adj),-1,dtype=int)
    return maximum_bipartite_matching(csr_matrix(adj),perm_type='column')
def essential(neighbors,assignment):
    # Traverse alternating paths starting at every unmatched reference.
    owner={int(j):i for i,j in enumerate(assignment) if j>=0}
    assert len(owner)==sum(assignment>=0)
    free=set(np.flatnonzero(assignment<0))
    todo=list(free)
    while todo:
        i=todo.pop()
        for j in neighbors[i]:
            assert j in owner, 'augmenting path contradicts maximal cardinality'
            k=owner[j]
            if k not in free:
                free.add(k)
                todo.append(k)
    return np.array([i not in free for i in range(len(assignment))],dtype=bool)
def possible(a,b):
    # Two distinct detections can cover the two references, including after augmentation.
    return bool(a and b and (len(a)>1 or len(b)>1 or a[0]!=b[0]))
def local(adj): return [np.flatnonzero(row).tolist() for row in adj]
def exhaustive():
    graphs=0
    for m in range(4):
        for n in range(4):
            all_assignments=[v for v in itertools.product(range(-1,n),repeat=m)
                             if len(set(v)-{-1})==sum(t>=0 for t in v)]
            for bits in range(1<<(m*n)):
                adj=np.array([bool((bits>>k)&1) for k in range(m*n)],bool).reshape(m,n)
                valid=[v for v in all_assignments if all(j<0 or adj[i,j] for i,j in enumerate(v))]
                size=max(sum(t>=0 for t in v) for v in valid)
                best=[v for v in valid if sum(t>=0 for t in v)==size]
                nb=local(adj)
                expected=np.array([all(v[i]>=0 for v in best) for i in range(m)])
                for v in best: assert np.array_equal(essential(nb,np.array(v)),expected)
                for i,j in itertools.combinations(range(m),2):
                    assert possible(nb[i],nb[j])==any(v[i]>=0 and v[j]>=0 for v in best)
                graphs+=1
    return graphs
def toy():
    # m widely separated pairs. One exact detection omitted in either image.
    m=500
    y=np.array([(10*i+u,0.) for i in range(m) for u in (0.,3.)])
    e=nn(y)
    assert len(e)==m
    out=[]
    for missing in (len(y)-1,0):
        points=np.delete(y,missing,axis=0)
        adj=cdist(y,points)<=2
        a=maximum(adj)
        assert np.all(adj.sum(0)==1) and sum(a>=0)==len(points)
        assert np.array_equal(points[a[a>=0]],y[a>=0])
        out.append(dict(tp=len(points),fp=0,fn=1,f1=2*len(points)/(len(points)+len(y)),matched_error=0,
                        measurable_pairs=int((a[e]>=0).all(axis=1).sum()),first_pair=bool((a[:2]>=0).all())))
    assert out[0]['first_pair'] and not out[1]['first_pair']
    return out
def main():
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    lock=study/'lock.json'
    assert sha(lock)=='36b0b50e7f6e6523a0f2d47faac649535443c683ae6ae78dadfeedd4a11c7ae9'
    assert sha(study/'index.csv')==json.loads(lock.read_bytes())['files']['index.csv']
    base=study/'results/wei'
    v=json.loads((study/'results/verification.json').read_bytes())
    for name in ('assignments.npz','starter.npz','unet.npz','measurements.csv'):
        assert sha(base/name)==v['files']['wei/'+name]
    index=[r for r in rows(study/'index.csv') if r['dataset']=='wei']
    measured=rows(base/'measurements.csv')
    assert len(index)==94 and len(measured)==188
    with np.load(base/'assignments.npz',allow_pickle=False) as dat:
        assignments,offset=dat['pairs'],dat['offsets']
    results=[]
    details=[]
    for model in ['unet','starter']:
        with np.load(base/(model+'.npz'),allow_pickle=False) as dat:
            coords,cuts=dat['p'][:,:2],dat['cuts']
        for pos,row in enumerate(index):
            key=row['image_id']
            with np.load(ev/row['file'],allow_pickle=False) as r:
                y=r['xy']
                assert hashlib.sha256(y.tobytes()).hexdigest()==row['reference_hash']
            y=y.astype(float)
            e=nn(y)
            rid=2*pos+int(model=='starter')
            old=measured[rid]
            assert old['image_id']==key and old['detector']==model
            a=assignments[offset[rid]:offset[rid+1]]
            raw,sm=(a[e]>=0).all(axis=1).T
            lost=raw & ~sm
            assert int(raw.sum())==int(old['raw_edges']) and int(lost.sum())==int(old['lost'])
            force=[]
            graphs=[]
            for h in range(2):
                k=2*pos+h
                d=cdist(y,coords[cuts[k]:cuts[k+1]])
                adj=d<=2.0
                match=a[:,h]
                idx=np.flatnonzero(match>=0)
                assert np.all(adj[idx,match[idx]]) and len(idx)==sum(maximum(adj)>=0)
                nb=local(adj)
                force.append(essential(nb,match))
                graphs.append(nb)
            missing=collisions=ambiguous=0
            for i,j in e[lost]:
                left,right=graphs[1][i],graphs[1][j]
                raw_certain=bool(force[0][i] and force[0][j])
                sm_possible=possible(left,right)
                no_hit=bool(not left or not right)
                certain=raw_certain and not sm_possible
                if certain:
                    if no_hit:missing+=1
                    else:collisions+=1
                else:ambiguous+=1
                details.append(dict(image_id=key,detector=model,ref_i=i,ref_j=j,raw_both_required=raw_certain,
                    smooth_i_candidates=len(left),smooth_j_candidates=len(right),
                    smooth_possible=sm_possible,forced_loss=certain))
            results.append(dict(image_id=key,detector=model,recorded_loss=int(lost.sum()),forced=missing+collisions,
                                missing=missing,collision=collisions,assignment_dependent=ambiguous))
    table(here/'by-field.csv',results)
    table(here/'by-spacing.csv',details)
    summary=dict(analysis='Exploratory assignment audit on previously scored Wei fields',lock=sha(lock),
                 graphs_enumerated=exhaustive(),toy=toy(),fields=len(index),
                 examples=[r for r in results if r['image_id'] in ('wei-0021','wei-0022')])
    for model in ['unet','starter']:
        summary[model]={k:sum(r[k] for r in results if r['detector']==model) for k in
            ['recorded_loss','forced','missing','collision','assignment_dependent']}
    (here/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary))
if __name__=='__main__':main()
