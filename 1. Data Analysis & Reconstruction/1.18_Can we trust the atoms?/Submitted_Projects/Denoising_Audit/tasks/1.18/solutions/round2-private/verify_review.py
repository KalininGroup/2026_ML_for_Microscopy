import math,json,sys
from pathlib import Path
import numpy as np
if not __debug__: raise RuntimeError("Enable assertions")
D=Path(sys.argv[1])
arms=['gauss1','simple1','crystal1']
def read(p):return json.loads(p.read_text())
def match(xy,truth):
    # Enumerate feasible subsets in each connected bipartite component.
    edges={}
    for i,point in enumerate(xy):
        for j,q in enumerate(truth):
            d=math.dist(point,q)
            if d<=2: edges.setdefault(i,{})[j]=d
    found={}
    while edges:
        i=next(iter(edges))
        js=set(edges[i])
        while True:
            ii=[a for a in edges if js.intersection(edges[a])]
            more=set().union(*(edges[a] for a in ii))
            if more==js: break
            js=more
        def search(k,pairs,cost):
            if k==len(ii):return (-len(pairs),cost,tuple(pairs))
            u=ii[k]
            choices=[search(k+1,pairs,cost)]
            for j,d in edges[u].items():
                if j not in dict(pairs):
                    choices.append(search(k+1,pairs+[(j,u)],cost+d))
            return min(choices)
        found.update(search(0,[],0)[2])
        for a in ii:del edges[a]
    return found
assert match([[0,0],[2,0]],[[1,0],[-2,0]])=={0:1,1:0}
assert match([],[[1,0]])=={} and match([[0,0]],[[2.00001,0]])=={}
def check(r,a):
    for k in ('group_id','family','image_id','noise_level','weak','vacant','cohort','shear'):
        assert r.get(k)==a.get(k)
    s=r['sites']
    xy=s['xy']
    ref=a['truth']
    assert all(len(q)==2 and all(math.isfinite(x) and 0<=x<64 for x in q) for q in xy+ref)
    links=match(xy,ref)
    assert links=={int(j):i for j,i in s['matched'].items()}
    extra=sorted(set(range(len(xy)))-set(links.values()))
    missing=sorted(set(range(len(ref)))-set(links))
    err={j:math.dist(ref[j],xy[i]) for j,i in links.items()}
    shifts=sorted(j for j,d in err.items() if d>.5)
    assert (extra,missing,shifts)==(s['extra'],s['missing'],s['shifted'])
    tp,fp,fn=len(links),len(extra),len(missing)
    assert (tp,fp,fn,len(shifts))==(r['tp'],r['fp'],r['fn'],r['shifted'])
    assert abs(sum(err.values())-r['matched_distance_sum_px'])<1e-9
    f=2*tp/(len(xy)+len(ref))
    assert abs(f-r['f1'])<1e-12
    weak=set(a.get('weak',[]))
    void=a.get('vacant',[])
    return dict(tp=tp,fp=fp,fn=fn,dist=sum(err.values()),shift=len(shifts),bad=int(f<.8),weak=len(weak),
        weak_tp=len(weak.intersection(links)),vacancies=len(void),fills=len(match([xy[i] for i in extra],void)),err=err,
        xy={j:xy[i] for j,i in links.items()})
def divide(x,y):return x/y if y else None
def pool(rows):
    x={k:sum(r[k] for r in rows) for k in rows[0] if k not in ('err','xy')}
    u,v,w=x['tp'],x['fp'],x['fn']
    return dict(**x,n=len(rows),f1=2*u/(2*u+v+w),precision=divide(u,u+v),recall=u/(u+w),
        mean_error_px=divide(x['dist'],u),shift_rate=divide(x['shift'],u),weak_recall=divide(x['weak_tp'],x['weak']),
        vacancy_fill_rate=divide(x['fills'],x['vacancies']))
def changes(own,base,ids):
    lost=recovered=common=moved=0
    d1=d2=0.
    for i in ids:
        a,b=own[i],base[i]
        l,r=set(a['err']),set(b['err'])
        lost+=len(r-l)
        recovered+=len(l-r)
        for j in l&r:
            common+=1
            d1+=a['err'][j]
            d2+=b['err'][j]
            moved+=math.dist(a['xy'][j],b['xy'][j])>.5
    return dict(lost=lost,recovered=recovered,common=common,moved=moved,common_error_px=[d1/common,d2/common])
def interval(x):
    z=np.array(x)
    return np.percentile(z[np.random.default_rng(77118).integers(len(z),size=(10000,len(z)))].mean(axis=1),[2.5,97.5]).tolist()
def assess(seed):
    runs={m:read(D/seed/(m+'.json')) for m in arms}
    anchor=runs['gauss1']['records']
    groups=[f's{seed}-g{g:02d}' for g in range(24)]
    order={g:sorted([g+'-'+str(i) for i in range(8)],key=lambda k:(-anchor[k]['rank'],k)) for g in groups}
    for keys in order.values():
        for rank, key in enumerate(keys, 1):
            for run in runs.values():
                item = run['records'][key]
                assert item['rank_in_scene'] == rank
                assert item['flag_at_4'] == (rank > 4)
                assert item['flag_at_6'] == (rank > 6)
    keep={q:[k for g in groups for k in order[g][:q]] for q in (2,4,6,8)}
    cohorts={g:anchor[order[g][0]].get('cohort',anchor[order[g][0]]['family']) for g in groups}
    assert len(set(cohorts.values()))==4 and all(list(cohorts.values()).count(c)==6 for c in cohorts.values())
    assert all(math.isfinite(r['rank']) for r in anchor.values())
    assert len(set(run['images_sha256'] for run in runs.values()))==1
    scores={}
    rows={}
    for m,run in runs.items():
        assert run['seed']==int(seed) and run['method']==m and set(run['records'])==set(keep[8])
        assert all(r['image_id']==k and r['group_id']==k[:-2] for k,r in run['records'].items())
        rr=rows[m]={k:check(r,anchor[k]) for k,r in run['records'].items()}
        curve={}
        for q,ids in keep.items():
            obj=pool([rr[k] for k in ids])
            obj['crowd']=pool([rr[k] for k in ids if anchor[k]['family']=='crowded'])['f1']
            for key,source in run['summary'][str(q)].items():
                key={'shifted':'shift','n_images':'n'}.get(key,key)
                assert abs(obj[key]-source)<1e-10
            curve[q]=obj
        losses={}
        for g in groups:
            ll=[]
            for q in (4,6):
                value=1-pool([rr[k] for k in order[g][:q]])['f1']
                assert abs(value-run['instances'][g+'_'+str(q)])<1e-12
                ll.append(value)
            losses[g]=sum(ll)/2
        primary=sum(losses.values())/24
        assert abs(primary-run['score'])<1e-12
        strata={}
        for c in sorted(set(cohorts.values())):
            gg=[g for g in groups if cohorts[g]==c]
            strata[c]=dict(primary=sum(losses[g] for g in gg)/6,full=pool([rr[k] for g in gg for k in order[g]]))
        scores[m]=dict(primary=primary,losses=losses,curve=curve,cohorts=strata,
            inference_including_rank_s=run['seconds']+(runs['gauss1']['seconds'] if m!='gauss1' else 0))
    diffs={}
    c=scores['crystal1']
    for m in arms[:2]:
        base=scores[m]
        diff={g:c['losses'][g]-base['losses'][g] for g in groups}
        lo,hi=interval(list(diff.values()))
        x,y=c['curve'][8],base['curve'][8]
        guard=dict(misses=x['fn']<y['fn'],extras=x['fp']<y['fp'],shift_rate=x['shift_rate']<y['shift_rate'],crowded_f1=x['crowd']>y['crowd'])
        worst=max(diff,key=diff.get)
        ids=order[worst][:6]
        worst_id=max(ids,key=lambda i: runs[m]['records'][i]['f1']-runs['crystal1']['records'][i]['f1'])
        diffs[m]=dict(delta=c['primary']-base['primary'],ci95=[lo,hi],robust=hi<0,guard=guard,
            wins=sum(v<0 for v in diff.values()),ties=sum(v==0 for v in diff.values()),losses=sum(v>0 for v in diff.values()),
            worst_group=worst,worst_cohort=cohorts[worst],worst_delta=diff[worst],worst_example=worst_id,
            example_f1=[runs[a]['records'][worst_id]['f1'] for a in ('crystal1',m)],
            ratio=base['primary']/c['primary'],tenfold=c['primary']<=base['primary']/10,
            changes={q:changes(rows['crystal1'],rows[m],ids) for q,ids in keep.items()})
        if seed=='40118501':
            diffs[m]['stress_guard']={'vacancy_fills':x['fills']<=y['fills'],'weak_recall':x['weak_recall']>=y['weak_recall']}
    return dict(images_sha256=runs['gauss1']['images_sha256'],order=order,scores=scores,lattice_minus_control=diffs,cohorts=cohorts)

# Compare independent rematching with the saved aggregate record.
def compare(actual, expected, path):
    if isinstance(expected, dict):
        for k, v in expected.items():
            compare(actual[k], v, path + '/' + k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, v in enumerate(expected):
            compare(actual[i], v, path + '/' + str(i))
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), path
    else:
        assert actual == expected, path


saved = read(Path(__file__).with_name('evidence.json'))['panels']
for seed in ('40118500', '40118501'):
    actual = json.loads(json.dumps(assess(seed), allow_nan=False))
    expected = saved[seed]
    assert actual['images_sha256'] == expected['images_sha256']
    for method, row in expected['scores'].items():
        compare(actual['scores'][method],
                {k: row[k] for k in ('primary', 'curve', 'cohorts')},
                seed + '/' + method)
    for method, row in expected['lattice_minus_control'].items():
        delta = actual['lattice_minus_control'][method]
        delta['full_common'] = delta['changes']['8']
        compare(delta, row, seed + '/contrast/' + method)
    if seed == '40118501':
        scores = actual['scores']
        diff = [scores['crystal1']['losses'][g] - scores['simple1']['losses'][g]
                for g, cohort in actual['cohorts'].items() if cohort == 'shear']
        assert len(diff) == 6 and all(v > 0 for v in diff)
    print(seed, 'saved aggregate match')
