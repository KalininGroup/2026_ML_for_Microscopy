import numpy as np, json, hashlib, time
from scenes import simulated
from methods import detect
from measure import support, evaluate
from starter.metrics import pooled

def run(seed,method,out,generate=simulated):
    records={}
    elapsed=0.
    h=hashlib.sha256()
    for meta,im,truth in generate(seed):
        start=time.perf_counter()
        pred=detect(im,method)
        if method=='gauss1':
            rank=(support(im,pred)*pred['image_confidence'])**.5
        elapsed+=time.perf_counter()-start
        h.update(im.tobytes())
        metrics,sites=evaluate(pred,truth)
        record=dict(**meta,**metrics,sites=sites)
        if method=='gauss1': record.update(rank=rank,truth=truth.tolist())
        records[meta['image_id']]=record
    panel=dict(method=method,seed=seed,seconds=elapsed,images_sha256=h.hexdigest(),records=records)
    anchor=panel if method=='gauss1' else json.loads((out/'gauss1.json').read_text())
    assert anchor['images_sha256']==panel['images_sha256']
    groups={}
    for k,r in anchor['records'].items(): groups.setdefault(r['group_id'],[]).append(k)
    assert len(groups)==24 and all(len(g)==8 for g in groups.values())
    # Relative confidence flags only. The same rank is shared by all methods.
    for ids in groups.values():
        ordered = sorted(ids, key=lambda i: (-anchor['records'][i]['rank'], i))
        for rank, key in enumerate(ordered, 1):
            records[key]['rank_in_scene'] = rank
            records[key]['flag_at_4'] = rank > 4
            records[key]['flag_at_6'] = rank > 6
    instances={}
    stats={}
    for q in (2,4,6,8):
        kept=[]
        for g,ids in groups.items():
            items=[records[k] for k in sorted(ids,key=lambda i:(-anchor['records'][i]['rank'],i))[:q]]
            kept+=items
            if q in (4,6): instances[f'{g}_{q}']=1-pooled(items)['f1']
        stats[q]=dict(**pooled(kept),shifted=sum(r['shifted'] for r in kept),crowd=pooled([r for r in kept if r['family']=='crowded'])['f1'])
    panel.update(score=float(np.mean(list(instances.values()))),summary=stats,instances=instances)
    with (out/(method+'.json')).open('x') as f: json.dump(panel,f,allow_nan=False)
    return panel

