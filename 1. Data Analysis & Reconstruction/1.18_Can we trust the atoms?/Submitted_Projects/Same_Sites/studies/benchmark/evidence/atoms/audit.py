"""Stand-alone cross-check. Uses CSV outputs and original hashes. No imports from the scorer."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from collections import defaultdict, Counter
from itertools import groupby
import csv, json, hashlib, sys, math

def check(ok,why):
    if not ok: raise ArithmeticError(why)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads(p.read_bytes())
def stream(file):
    with file.open(newline='') as f:yield from csv.DictReader(f)
def grouped(p):
    for k,g in groupby(stream(p),key=lambda r:r['image_id']):
        yield k,list(g)
def audit(d):
    ff=list(stream(d/'frames.csv'))
    byid={r['image_id']:r for r in ff}
    check(len(ff)==len(byid),'duplicate')
    n=len(ff)
    groups=sorted(set(r['group_id'] for r in ff))
    pools=Counter(r['group_id'] for r in ff)
    expected=1 if n==10 else 12
    check(set(pools.values())=={expected},'parent sizes')
    site_count=edge_count=0
    pair_stream=iter(grouped(d/'pairs.csv'))
    current=next(pair_stream,None)
    for ((k,p),(sid,s),r) in zip(grouped(d/'predictions.csv'),grouped(d/'sites.csv'),ff,strict=True):
        check(k==sid==r['image_id'],'image id join')
        links=[]
        if current and current[0]==k:
            links=current[1];current=next(pair_stream,None)
        xy=np.array([(float(q['x']),float(q['y'])) for q in s],dtype=float)
        check(len(xy)==int(r['refs']),'refs')
        distances=cdist(xy,xy)
        np.fill_diagonal(distances,np.inf)
        graph=set()
        if len(xy)>1:
            for i,vector in enumerate(distances):
                for j in np.flatnonzero(vector==vector.min()):
                    graph.add((min(i,j),max(i,j)))
        check(len(graph)==len(links)==int(r['edges']) and graph=={(int(e['site_a']),int(e['site_b'])) for e in links},'reference graph')
        edge_count+=len(graph);site_count+=len(xy)
        def arr(name):
            pp=[q for q in p if q['method']==name]
            check(pp and (all(q['x'] and q['y'] for q in pp) or len(pp)==1 and not pp[0]['x'] and not pp[0]['y']),'blank')
            return np.array([[float(q['x']),float(q['y'])] for q in pp if q['x']]).reshape(-1,2)
        check(np.array_equal(arr('agreement'),arr('gaussian')),'changed predictions')
        check(all(float(q['image_confidence'])==float(r['agreement']) for q in p if q['method']=='agreement'),'confidence export')
        for meth,tag,field in [('raw','raw','raw_f1'),('gaussian','smooth','f1')]:
            pred=arr(meth)
            indices=np.array([int(q[tag+'_index']) for q in s])
            ok=indices>=0
            check(len(set(indices[ok]))==ok.sum() and len(pred)==int(r[tag+'_n']),'duplicate index')
            f=2*ok.sum()/(len(xy)+len(pred)) if len(xy)+len(pred) else 1.
            check(abs(f-float(r[field]))<1e-12,'F1')
            ds=np.linalg.norm(pred[indices[ok]]-xy[ok],axis=1)
            check(np.all(ds<=2.+1e-12) and abs(ds.sum()-float(r[tag+'_error_total']))<1e-8,'error')
            kept=0
            for q in links:
                i,j=int(q['site_a']),int(q['site_b'])
                val=q[tag+'_bias_px']
                if ok[i] and ok[j]:
                    observed=np.linalg.norm(pred[indices[i]]-pred[indices[j]])
                    check(abs(float(val)-(observed-distances[i,j]))<1e-10,'distance')
                    kept+=1
                else:check(val=='','filled absent pair')
            check(kept==int(r[tag+'_edges']),'edge count')
    check(current is None,'unaccounted edge group')
    coverage=list(stream(d/'coverage.csv'))
    for t in coverage:
        part=[r for r in ff if t['stratum']=='all' or r['noise_level']==t['stratum']]
        order=sorted(part,key=lambda r:(-float(r[t['rank']]),r['image_id']))
        k=math.ceil(len(part)*float(t['requested_coverage']))
        kept=order[:k]
        good=sum(float(r['f1'])>=.8 for r in kept)
        check(k==int(t['accepted_images']) and good==int(t['accepted_pass']) and
              good/len(part)==float(t['reliable_yield']),'rank rule')
    probes=0
    if n!=10:
        byparent=defaultdict(list)
        for q in ff:byparent[q['group_id']].append(q)
        rng=np.random.default_rng(118)
        draw_rows=list(stream(d/'draws.csv'))
        check(len(draw_rows)==10000,'draws')
        for j in range(10000):
            sample=rng.integers(0,len(groups),size=len(groups))
            if j%373!=0 and j!=9999:continue
            entries=[r for ix in sample for r in byparent[groups[ix]]]
            for rank in ['agreement','starter','noise','count_gap','nonzero']:
                selected=sorted(entries,key=lambda r:(-float(r[rank]),r['image_id']))[:3*n//4]
                check(sum(float(r['f1'])>=.8 for r in selected)==int(draw_rows[j][rank]),'bootstrap replay')
                probes+=1
        intervals=get(d/'metrics.json')['intervals']
        for field in intervals:
            v=[float(r[field]) for r in draw_rows]
            check(np.allclose(np.percentile(v,[2.5,50.,97.5]),intervals[field],rtol=0,atol=1e-10),'bounds')
    return dict(images=n,parents=len(groups),sites=site_count,edges=edge_count,coverage_rows=len(coverage),
                reranked_checks=probes,verified=True)
def audit_run(root):
    root=Path(root)
    receipt=get(root/'receipt.json')
    check(receipt['status']=='complete','partial')
    for s,h in receipt['hashes'].items():
        check(digest(root/s)==h,s)
    a,b=[audit(root/n) for n in ('ladder','experimental')]
    return dict(hashed=len(receipt['hashes']),synthetic=a,transfer=b)
if __name__=='__main__':print(json.dumps(audit_run(sys.argv[1]),indent=2))
