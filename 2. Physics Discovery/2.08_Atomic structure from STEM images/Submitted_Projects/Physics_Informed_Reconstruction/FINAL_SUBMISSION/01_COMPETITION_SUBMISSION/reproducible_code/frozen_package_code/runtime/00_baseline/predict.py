"""Run within a staged directory. E1 uses only anonymized blind outputs. Controls use only appropriate measurements."""
from pathlib import Path
import numpy as np,json,pickle,gzip,re,time,sys
from geometry import geometry
from physics import E,features
from solver import search
from scattering_model_v2 import rerank
pri=pickle.load(open('models/priors.pkl','rb'));weights=json.load(open('models/weights.json'))
def infer(q,obs,geo=None):
 start=time.perf_counter()
 a=re.findall(r'([A-Z][a-z]?)(\d+)',q);el=[e for e,h in a];v=[int(h) for e,h in a];z=np.array([E[e][0] for e in el])
 w=np.array(obs['weights']);pool=rerank(search(v,z,w),z,w) if 0<len(w)<=12 and w.sum()>0 else []
 result=dict(weights=w.tolist(),Y=[p[2].tolist() for p in pool])
 if pool:
  F=features(v,el,geo if geo is not None else geometry(obs['uv'],obs['L']),pool,pri)
  for key,b in weights.items():
   s=F@b;j=np.argsort(s,kind='stable');result[key]=j.tolist();result[key+'_gap']=float(s[j[1]]-s[j[0]]) if len(j)>1 else None
 result['seconds']=time.perf_counter()-start+obs.get('runtime',0)
 return result
def run(i,r,ex):
 t=r['token'];q=r['q'];dst=Path('pred')/ex/(t+'.json.gz')
 dst.parent.mkdir(exist_ok=True,parents=True)
 if dst.exists():return
 f=Path('out' if ex=='E1' else ex)/(t+'.json')
 if not f.exists():return
 a=json.load(open(f));results={}
 if ex=='E1':
  a=dict(runtime=a['runtime'],**{k:json.loads(a['winner'][k]) for k in ('L','uv','weights')})
 if ex=='theory':
  w=np.array(a['weights']);st=time.perf_counter();g=geometry(a['uv'],a['L']);a['runtime']=time.perf_counter()-st
  results['E5']=infer(q,a,g)
  for pct in [1,3,5,10]:
   for seed in [11,37,83]:
    y=np.maximum(1.e-8,w+np.random.default_rng([seed,i]).normal(size=len(w))*pct/100)
    results[f'E4_{pct}_{seed}']=infer(q,dict(a,weights=y/y.max()),g)
 else:results[ex]=infer(q,a)
 dst.with_suffix('.tmp').write_bytes(gzip.compress(json.dumps(results,separators=(',',':')).encode(),compresslevel=2,mtime=0));dst.with_suffix('.tmp').rename(dst)
for ex in sys.argv[1:]:
 for i,r in enumerate(json.load(open('inputs.json'))):run(i,r,ex)
 print(ex,len(list((Path('pred')/ex).glob('*.gz'))))
