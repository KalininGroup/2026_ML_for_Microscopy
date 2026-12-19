"""Run official scoring with matched seeds; save JSON after each completed run."""
import argparse, importlib.util, json, sys, time
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('--upstream',type=Path,required=True); p.add_argument('--seeds',nargs='+',type=int,default=[17,42]); p.add_argument('--out',type=Path,default=Path('benchmark_results.json')); p.add_argument('--quick',action='store_true',help='Only baseline and default candidate, one hard seed'); p.add_argument('--validate',action='store_true',help='Evaluate only selected filter and starter on reserved seeds'); p.add_argument('--candidate',type=Path,default=Path(__file__).with_name('filter.py')); args=p.parse_args()
root=args.upstream.resolve(); sys.path.insert(0,str(root)); from scoring import score, load_filter
if not (root/'data/index.json').is_file(): raise SystemExit('Official data/index.json missing; clone official repository first.')
source=Path(__file__).with_name('filter.py').read_text(); variants=Path(__file__).with_name('variants'); variants.mkdir(exist_ok=True)
configs={'default':(.85,0,1), 'global':(0,0,1), 'spatial_full':(1,0,1), 'linear_mix':(.85,.6,1), 'sensitive':(.85,0,.75), 'conservative':(.85,0,1.3), 'no_flags':(.85,0,0)}
entries={'starter':root/'starter_filter.py'}
if args.validate: entries['selected']=args.candidate.resolve()
else:
    for name,(s,l,f) in configs.items():
        if args.quick and name!='default': continue
        path=variants/(name+'.py'); path.write_text(source.replace('SPATIAL = 0.85',f'SPATIAL = {s}').replace('LINEAR_MIX = 0.0',f'LINEAR_MIX = {l}').replace('FLAG_LEVEL = 1.0',f'FLAG_LEVEL = {f}')); entries[name]=path
jobs=[('plain',0)]+[('hard',s) for s in (args.seeds[:1] if args.quick else args.seeds)]
rows=[]
for mode,seed in jobs:
    for name,path in entries.items():
        print(f'\n{mode} seed={seed} {name}',flush=True); start=time.perf_counter()
        def progress(n,total):
            if n%50==0 or n==total: print(f'  {n}/{total}',flush=True)
        result=score(load_filter(str(path)),str(root/'data'),light=mode=='hard',anomalies=mode=='hard',seed=seed,progress=progress)
        row=dict(candidate=name,mode=mode,seed=seed,elapsed_s=round(time.perf_counter()-start,2),**result); rows.append(row)
        args.out.write_text(json.dumps(rows,indent=2)); print(f"score={result['score']:.3f} match={result['match']:.3f} stable={result['stable']:.3f} kept={result['kept']:.3f} F1={result['flags_f1']:.3f}",flush=True)
print('\nMean hard scores (lower is better):')
for name in sorted(entries,key=lambda k:sum(r['score'] for r in rows if r['candidate']==k and r['mode']=='hard')):
    vals=[r['score'] for r in rows if r['candidate']==name and r['mode']=='hard']; print(f'{name}: {sum(vals)/len(vals):.3f}')
