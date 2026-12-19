"""Matched-seed benchmark; independent candidates, checkpointed completed scores."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, sys, time, hashlib
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--upstream',type=Path,default=Path('upstream'))
p.add_argument('--out',type=Path,default=Path('results_v03.json'))
p.add_argument('--seeds',nargs='+',type=int,default=[17])
p.add_argument('--candidates',nargs='+',default=['starter','conservative','blend25','blend50'])
p.add_argument('--mode',choices=['plain','hard','both'],default='both')
p.add_argument('--resume',action='store_true')
a=p.parse_args(); root=a.upstream.resolve(); sys.path.insert(0,str(root))
from scoring import score,load_filter
here=Path(__file__).resolve().parent; source=(here/'filter_v03.py').read_text(); variants=here/'variants_v03'; variants.mkdir(exist_ok=True)
# All variants use the same detector except threshold or image normalization.
configs={'conservative':(1.2,0.,False),'strict14':(1.4,0.,False),'strict16':(1.6,0.,False),'blend25':(1.2,.25,False),'blend50':(1.2,.5,False),'learned':(1.2,0.,True),'learned_blend25':(1.2,.25,True)}
entries={'starter':root/'starter_filter.py'}
import shutil
for name in a.candidates:
    if name=='starter': continue
    if name not in configs: p.error('Unknown candidate '+name)
    flag,blend,learned=configs[name]; path=variants/(name+'.py'); threshold=.5
    if learned:
        report=json.loads((here/'training_v03.json').read_text()); threshold=report['hard_oof']['threshold']; shutil.copyfile(here/'detector_v03.npz',variants/'detector_v03.npz')
    path.write_text(source.replace('FLAG_LEVEL = 1.2',f'FLAG_LEVEL = {flag}').replace('COLOR_BLEND = 0.0',f'COLOR_BLEND = {blend}').replace('MODEL_ENABLED = False',f'MODEL_ENABLED = {learned}').replace('MODEL_THRESHOLD = 0.5',f'MODEL_THRESHOLD = {threshold}'),encoding='utf-8'); entries[name]=path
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
        key=dict(candidate=name,mode=mode,seed=seed,filter_sha256=digest,scorer_sha256=scorer_hash,index_sha256=index_hash,model_sha256=hashlib.sha256((variants/'detector_v03.npz').read_bytes()).hexdigest() if name.startswith('learned') else None)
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
