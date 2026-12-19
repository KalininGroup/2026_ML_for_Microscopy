"""Public benchmark wiring check, deterministic stop only. Expected one exact start per cube."""
from pathlib import Path
import sys,os,datetime,json,csv,hashlib,time
here=Path(__file__).parent.resolve()
up=here/'evidence/upstream'
sys.path.insert(0,str(up))
if os.environ.get('SEM_OLD_DEPS'):
    deps=Path(os.environ['SEM_OLD_DEPS'])
    sys.path.extend([str(deps/'gym-deps'),str(deps/'onnx-deps')])
from sem_fastgym import evaluate_controller
def floor(sim):sim.stop()
base=Path(os.environ.get('SEM_DATA',str(here.parent/'sem_fastgym_v1')))
cfg=json.loads((up/'configs/folds_cv5.json').read_text(encoding="utf-8"))
folder=here/'public-sanity'
folder.mkdir(exist_ok=False)
(folder/'expectation.txt').write_text('Check only scorer plumbing, no image processing or method decisions. Exact success for STOP at start if and only if iz=ix=iy=0. One correct start per volume. Fail if no complete fold partition, any discrepancies in classifications, or any step count other than 1. '+datetime.datetime.now().astimezone().isoformat())
allids=set()
checks=[]
for i in range(5):
    out=folder/f'fold{i}.csv'
    r=evaluate_controller(floor,base,fold=i,save_csv=out)
    eps=r.pop('episodes')
    assert all(t['steps']==1 and (bool(t['success'])== (t['start_offset']==[0,0,0] or t['start_offset']==(0,0,0))) for t in eps)
    assert sum(t['success'] for t in eps)==8
    for v in r['per_volume']:
        assert v not in allids
        allids.add(v)
    print(i,len(eps),len(allids),flush=True)
    checks.append(r)
assert sum(r['n_episodes'] for r in checks)==25346 and len(allids)==40
(folder/'summary.json').write_text(json.dumps(checks,indent=2))
