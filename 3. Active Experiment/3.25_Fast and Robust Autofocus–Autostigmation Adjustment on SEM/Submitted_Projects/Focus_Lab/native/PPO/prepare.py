"""Verify the archive, holdouts and tensor shapes. Never execute a checkpoint's serialized model code."""
from pathlib import Path
import numpy as np, os,sys,json,zipfile,hashlib,datetime,csv
here=Path(__file__).resolve().parent
src=Path(os.environ['PPO_SOURCE'])
out=Path(os.environ['NATIVE_WORK'])/'ppo-private'
out.mkdir(exist_ok=True)
sys.path.insert(0,os.environ['KG_UP'])
from sem_fastgym.actions import Action
from sem_fastgym.agent.artifacts import load_run
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
zfile=src.with_suffix('.zip')
assert sha(zfile)=='9ca43bb848344ef83b9a768217051aef7215a747d696aea6a5337d17513376fa'
with zipfile.ZipFile(zfile) as z:
    assert z.testzip() is None
    for p in (src.rglob('*')):
        if p.is_file():assert p.read_bytes()==z.read(p.relative_to(src.parent).as_posix())
folds=json.loads((Path(os.environ['KG_UP'])/'configs/folds_cv5.json').read_text())['folds']
with (src/'folds_cv5_volumes.csv').open(encoding='utf-8-sig')as f:csvfold=list(csv.DictReader(f))
assert len(csvfold)==40
models=[]
assert len(list(src.rglob('policy_state_dict.pt')))==16
for f in folds:
    i=f['fold']
    assert set(f['val'])=={r['volume_id'] for r in csvfold if int(r['fold'])==i}
    for seed in range(3):
        path=src/'cv5_plain47_64_64_32'/('seed%d'%seed)/('fold%d'%i)
        loaded=load_run(path)
        split=loaded.split_info
        cfg=loaded.config
        assert cfg.seed==seed and cfg.fold==i and split['seed']==seed and split['fold']==i
        assert set(split['train'])==set(f['train']) and set(split['val'])==set(f['val']) and not split['test']
        assert len(split['train'])==32 and len(split['val'])==8 and not (set(split['train']) & set(split['val']))
        assert cfg.area_margin==2 and cfg.action_set=='full13' and cfg.plain_history==5 and cfg.out_of_bounds=='infinite_bound_beam'
        assert tuple(cfg.net_arch)==(64,64,32) and cfg.total_timesteps==3500000
        assert loaded.action_mapping['actions']=={str(int(k)):k.name for k in Action}
        assert json.loads((path/'observation_layout.json').read_text())['observation_dim']==47
        models.append(dict(seed=seed,fold=i,train=sorted(f['train']),val=sorted(f['val']),source_commit=loaded.versions['commit'],
            files={p.name:sha(p) for p in path.iterdir() if p.is_file()}))
assert len(set(m['files']['policy_state_dict.pt'] for m in models))==15
assert len(json.loads((src/'full_dataset_all40/split_info.json').read_text())['train'])==40
print('splits valid',flush=True)
import torch,io
torch.set_num_threads(1)
for m in models:
    path=src/'cv5_plain47_64_64_32'/('seed%d'%m['seed'])/('fold%d'%m['fold'])
    state=torch.load(path/'policy_state_dict.pt',map_location='cpu',weights_only=True)
    with zipfile.ZipFile(path/'model.zip') as z:
        assert z.getinfo('policy.pth').file_size<2000000
        other=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
        assert state.keys()==other.keys() and all(torch.equal(state[k],other[k]) for k in state)
    a={}
    for i,name in enumerate(['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','mlp_extractor.policy_net.4','action_net']):
        w,b=state[name+'.weight'],state[name+'.bias']
        assert tuple(w.shape)==[(64,47),(64,64),(32,64),(13,32)][i]
        assert torch.isfinite(w).all() and torch.isfinite(b).all()
        a['w'+str(i)]=w.numpy();a['b'+str(i)]=b.numpy()
    np.savez(out/('f%ds%d.npz'%(m['fold'],m['seed'])),**a)
manifest=dict(source=sha(zfile),models=models,excluded='full_dataset_all40',time=datetime.datetime.now().astimezone().isoformat(),
    hashes={p.name:sha(p) for p in here.iterdir() if p.suffix in {'.py','.md'}})
(here/'lock.json').write_text(json.dumps(manifest,indent=2))
print('15 distinct policies match their archives')

