"""Second check. Rebuild all observations from coordinates with a KD tree.
Solve each connected raw component with and without each tested endpoint by
dense linear assignment. No imports from audit.py. Use same arguments as audit.py.
"""
from pathlib import Path
import numpy as np
import csv, json, sys, hashlib
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
here=Path(__file__).parent.resolve()
study=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'study'
ev=Path(sys.argv[2]) if len(sys.argv)>2 else here.parent/'evidence'
def rows(f):
    with f.open(encoding='utf-8-sig',newline='')as io:return list(csv.DictReader(io))
def endpoint(i,y,raw,links,reverse):
    # Work in the one connected component. Forbidding one matched label either
    # decreases cardinality or leaves a maximum with a possibly larger distance.
    labels={i}
    pred=set()
    todo=[i]
    while todo:
        v=todo.pop()
        for k in links[v]:
            if k in pred: continue
            pred.add(k)
            for u in reverse[k]:
                if u not in labels:
                    labels.add(u)
                    todo.append(u)
    ids=sorted(labels)
    dist=np.linalg.norm(y[ids,None,:]-raw[None,sorted(pred),:],axis=-1)
    def solve(d):
        penalty=2*(len(ids)+1)
        cost=np.column_stack([np.where(d<=2,d,penalty**2),np.full((len(d),len(d)),penalty)])
        rr,cc=linear_sum_assignment(cost)
        good=cc<d.shape[1]
        return int(good.sum()),float(d[rr[good],cc[good]].sum())
    n,c=solve(dist)
    n0,c0=solve(np.delete(dist,ids.index(i),axis=0))
    assert n-n0 in (0,1)
    return n-n0, None if n!=n0 else c0-c
def main():
    if not __debug__: raise RuntimeError('Assertions must be enabled')
    old=rows(here/'by-spacing.csv')
    oldkeys={(v['detector'],v['image_id'],int(v['ref_i']),int(v['ref_j'])):v for v in old}
    index=[v for v in rows(study/'index.csv') if v['dataset']=='wei']
    folder=study/'results/wei'
    with np.load(folder/'assignments.npz',allow_pickle=False) as dat:
        assignments,offset=dat['pairs'],dat['offsets']
    out=[]
    for tag in ['unet','starter']:
        with np.load(folder/(tag+'.npz'),allow_pickle=False) as dat:points,cuts=dat['p'][:,:2],dat['cuts']
        for k,r in enumerate(index):
            key=r['image_id']
            with np.load(ev/r['file'],allow_pickle=False) as dat:y=dat['xy'].astype('float64')
            raw,smoothed=points[cuts[2*k]:cuts[2*k+1]],points[cuts[2*k+1]:cuts[2*k+2]]
            rt=cKDTree(raw)
            st=cKDTree(smoothed)
            yt=cKDTree(y)
            adj=yt.query_ball_tree(rt,2.)
            reverse=rt.query_ball_tree(yt,2.)
            nearest=st.query(y)[0]
            m=2*k+int(tag=='starter')
            a=assignments[offset[m]:offset[m+1]]
            rawok=a[:,0]>=0
            smoothok=a[:,1]>=0
            # Reconstruct the union of directed nearest-neighbour pairs independently.
            pairs=set()
            for u,rad in enumerate(yt.query(y,k=2)[0][:,1]):
                js=[v for v in yt.query_ball_point(y[u],rad+1e-8) if u!=v]
                ds=np.linalg.norm(y[js]-y[u],axis=1)
                for v,d in zip(js,ds):
                    if d==ds.min():pairs.add(tuple(sorted((u,v))))
            restore={}
            for i,j in sorted(pairs):
                if not(rawok[i] and rawok[j]) or (smoothok[i] and smoothok[j]): continue
                v=oldkeys.pop((tag,key,i,j))
                dmax=max(nearest[i],nearest[j])
                assert dmax>2
                for q in (i,j):
                    if q not in restore:restore[q]=endpoint(q,y,raw,adj,reverse)
                forced=bool(restore[i][0] and restore[j][0])
                assert forced==(v['forced_loss']=='True')
                if not forced:
                    print('Equal count alternatives',key,i,j,restore[i],restore[j])
                out.append(dict(detector=tag,image_id=key,ref_i=i,ref_j=j,required_i=restore[i][0],required_j=restore[j][0],
                    alternative_cost_increase_i_px=restore[i][1],alternative_cost_increase_j_px=restore[j][1],
                    smooth_nearest_i_px=nearest[i],smooth_nearest_j_px=nearest[j],farthest_endpoint_px=dmax))
    assert not oldkeys and len(out)==len(old)
    with (here/'distance-check.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    statistics=[]
    for tag,subset in [('unet',None),('starter',None),('unet','wei-0022')]:
        rr=[r for r in out if r['detector']==tag and (not subset or r['image_id']==subset)]
        d=[r['farthest_endpoint_px']for r in rr]
        missing={(r['image_id'],r['ref_'+q])for r in rr for q in ('i','j')if r['smooth_nearest_'+q+'_px']>2}
        statistics.append(dict(detector=tag,scope=subset or 'all',fields_with_loss=len({r['image_id']for r in rr}),
            missing_unique_field_sites=len(missing),n=len(d),beyond2=sum(x>2 for x in d),beyond3=sum(x>3 for x in d),
            median_max_distance_px=float(np.median(d))))
    for r in statistics:
        r.update({k:int(r[k])for k in ('beyond2','beyond3')})
    print(statistics)
    (here/'crosscheck.json').write_text(json.dumps(statistics,indent=2),encoding='utf8')
if __name__=='__main__':main()
