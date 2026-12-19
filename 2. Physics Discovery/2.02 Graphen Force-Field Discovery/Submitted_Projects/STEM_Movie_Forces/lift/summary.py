import json, numpy as np, os
rng=np.random.default_rng(0); PT=json.load(open('lift/patches.json')); out={}
for m in ['MACE','CHGNet','xTB','EA','Tersoff']:
    f=f'lift/lift_{m}.json'
    if not os.path.exists(f): continue
    d=json.load(open(f)); out[m]={}
    for env,pts in PT.items():
        ids={(p['frame'],p['site']) for p in pts[:10]}                       # same 10 sites for every model
        rows=[x for x in d.get(env,[]) if (x.get('frame'),x.get('site')) in ids and 'F_ratio' in x]
        if not rows: continue
        def med(key):
            v=np.array([x[key] for x in rows if x.get(key) is not None],float); b=[np.median(rng.choice(v,len(v))) for _ in range(2000)]
            return [round(float(np.median(v)),3)]+[round(float(q),3) for q in np.percentile(b,[2.5,97.5])]
        out[m][env]=dict(n=len(rows),h_Si=med('h_Si'),SiC_3D=med('SiC_3D'),F_site=med('F_site'),F_ratio=med('F_ratio'))
json.dump(out,open('lift/lift_summary.json','w'),indent=1)
for m,v in out.items():
    for env,r in v.items(): print(f"{m:8s} {env:10s} n={r['n']:2d}  h_Si {r['h_Si'][0]:.2f}  SiC3D {r['SiC_3D'][0]:.3f}  F_site {r['F_site'][0]:.2f}  F_ratio {r['F_ratio'][0]:.2f} [{r['F_ratio'][1]:.2f}-{r['F_ratio'][2]:.2f}]")
