from pathlib import Path
import os,json,gzip,csv,sys
import numpy as np
from evaluate import work,Actor,here,src,load_run,EnvFactory
from sem_fastgym import SEMFastGym
from concurrent.futures import ProcessPoolExecutor

def audit(m):
    i,seed=m['fold'],m['seed']
    ckpt=src/'cv5_plain47_64_64_32'/('seed%d'%seed)/('fold%d'%i)
    loaded=load_run(ckpt)
    model=Actor(i,seed)
    data=Path(os.environ['SEM_DATA'])
    with (data/'volumes.csv').open()as f:
        steps={r['volume_id']:tuple(int(r[c]) for c in ('step_dz_dac','step_dsx_dac','step_dsy_dac')) for r in csv.DictReader(f)}
    sample={}
    with gzip.open(here/'results'/('fold%d_seed%d.csv.gz'%(i,seed)),'rt')as f:
        for r in csv.DictReader(f):
            a=sample.setdefault((r['volume'],int(r['cap'])),[])
            if len(a)<2:a.append(r)
    count=matched=agree=0
    inputs=[];answers=[]
    mismatches=[]
    for (v,cap),rr in sample.items():
        raw=SEMFastGym(data,volume_id=v,max_steps=cap,open_world_margin=2,obs_mode='features',feature_config=loaded.feature_config,
                       action_mode='discrete13',action_set='full13',reward_config=loaded.config.reward)
        wrapper=EnvFactory.from_loaded_run(loaded)._wrap(raw)
        for r in rr:
            start=tuple(int(r[k])//step for k,step in zip(('z_dac','x_dac','y_dac'),steps[v]))
            obs,_=wrapper.reset(seed=seed,options={'start':start})
            path=[]
            for _ in range(cap):
                act,_=model.predict(obs)
                inputs.append(obs.copy());answers.append(act)
                path.append(act)
                obs,_,done,trunc,_=wrapper.step(act)
                if done or trunc:break
            ok=raw.sim.result.outcome=='success'
            count+=1
            matched+=int(bytes(path).hex()==r['actions'])
            agree+=int(ok==(r['outcome']=='success'))
            if bytes(path).hex()!=r['actions'] or ok!=(r['outcome']=='success'):
                mismatches.append([v,cap,start,r['outcome'],raw.sim.result.outcome])
        wrapper.close()
    assert count==32
    np.savez(work/'ppo-private'/('check_f%ds%d.npz'%(i,seed)),x=np.array(inputs),y=np.array(answers))
    return dict(fold=i,seed=seed,n=count,paths=matched,success_agreement=agree,issues=mismatches,decisions=len(inputs))
if __name__=='__main__':
    manifest=json.loads((here/'lock.json').read_text())
    with ProcessPoolExecutor(5) as pool:
        checks=list(pool.map(audit,manifest['models']))
    (here/'raw.json').write_text(json.dumps(checks,indent=2))
    print({k:sum(r[k] for r in checks) for k in ['n','paths','success_agreement','decisions']},flush=True)

