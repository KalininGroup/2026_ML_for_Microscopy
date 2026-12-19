"""Matched-seed benchmark; independent candidates, checkpointed completed scores."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, sys, time, hashlib
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--upstream',type=Path,default=Path('upstream'))
p.add_argument('--out',type=Path,default=Path('results_v02.json'))
p.add_argument('--seeds',nargs='+',type=int,default=[17])
p.add_argument('--candidates',nargs='+',default=['starter','hybrid','hybrid_fast','spatial_fast'])
p.add_argument('--mode',choices=['plain','hard','both'],default='both')
p.add_argument('--resume',action='store_true')
a=p.parse_args(); root=a.upstream.resolve(); sys.path.insert(0,str(root))
from scoring import score,load_filter
here=Path(__file__).resolve().parent; source=(here/'filter_v02.py').read_text(); variants=here/'variants_v02'; variants.mkdir(exist_ok=True)
# All variants use the same detector except threshold or image normalization.
configs={'hybrid':('hybrid',True,.85,1.),'hybrid_fast':('hybrid',False,.85,1.),'spatial_fast':('spatial',True,.85,1.),'hybrid_sensitive':('hybrid',True,.85,.8),'hybrid_conservative':('hybrid',True,.85,1.2),'hybrid_fast_sensitive':('hybrid',False,.85,.8),'hybrid_fast_conservative':('hybrid',False,.85,1.2)}
entries={'starter':root/'starter_filter.py'}
for name in a.candidates:
    if name=='starter': continue
    if name not in configs: p.error('Unknown candidate '+name)
    mode,ds,sp,flag=configs[name]; path=variants/(name+'.py')
    path.write_text(source.replace('COLOUR_MODE = "hybrid"',f'COLOUR_MODE = {mode!r}').replace('DETECT_SPATIAL = True',f'DETECT_SPATIAL = {ds}').replace('SPATIAL = 0.85',f'SPATIAL = {sp}').replace('FLAG_LEVEL = 1.0',f'FLAG_LEVEL = {flag}'),encoding='utf-8'); entries[name]=path
if a.out.exists() and not a.resume: p.error('Output exists; use --resume or choose a new path')
rows=json.loads(a.out.read_text()) if a.out.exists() else []
if not isinstance(rows,list): p.error('Expected JSON list')
scorer_hash=hashlib.sha256((root/'scoring.py').read_bytes()).hexdigest()
index_hash=hashlib.sha256((root/'data/index.json').read_bytes()).hexdigest()
def save():
    tmp=a.out.with_suffix(a.out.suffix+'.tmp'); tmp.write_text(json.dumps(rows,indent=2)); tmp.replace(a.out)
jobs=([('plain',0)] if a.mode in ('plain','both') else [])+([('hard',s) for s in a.seeds] if a.mode in ('hard','both') else [])
for mode,seed in jobs:
    for name in a.candidates:
        path=entries[name]; digest=hashlib.sha256(path.read_bytes()).hexdigest()
        key=dict(candidate=name,mode=mode,seed=seed,filter_sha256=digest,scorer_sha256=scorer_hash,index_sha256=index_hash)
        if any(r.get('status')=='ok' and all(r.get(k)==v for k,v in key.items()) for r in rows):
            print('SKIP completed:',name,mode,seed,flush=True); continue
        print(f'\n{mode} seed={seed} {name}',flush=True); started=time.perf_counter()
        def progress(n,total):
            if n%50==0 or n==total: print(f'  {n}/{total}',flush=True)
        try:
            result=score(load_filter(str(path)),str(root/'data'),light=mode=='hard',anomalies=mode=='hard',seed=seed,progress=progress)
            row=dict(**key,status='ok',elapsed_s=round(time.perf_counter()-started,2),**result)
            print(f"score={result['score']:.3f} match={result['match']:.3f} stable={result['stable']:.3f} kept={result['kept']:.3f} F1={result['flags_f1']:.3f}",flush=True)
        except Exception as e:
            row=dict(**key,status='failed',elapsed_s=round(time.perf_counter()-started,2),error=f'{type(e).__name__}: {e}'); print(row['error'],flush=True)
        rows.append(row); save()
print('\nCompleted scores (lower is better):')
for mode,seed in jobs:
    print(mode,seed)
    for r in sorted([r for r in rows if r.get('status')=='ok' and r['mode']==mode and r['seed']==seed and r['candidate'] in a.candidates],key=lambda r:r['score']):
        print(f"  {r['candidate']}: {r['score']:.3f} F1={r['flags_f1']:.3f}")
