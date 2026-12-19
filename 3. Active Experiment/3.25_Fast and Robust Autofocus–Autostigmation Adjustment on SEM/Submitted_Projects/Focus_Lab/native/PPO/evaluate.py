from pathlib import Path
import numpy as np, os,sys,json,zipfile,hashlib,datetime,csv,gzip
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
src=Path(os.environ['PPO_SOURCE'])
work=Path(os.environ['NATIVE_WORK'])
out=work/'ppo-private'
sys.path.insert(0,os.environ['KG_UP'])
from sem_fastgym.agent.artifacts import load_run
from sem_fastgym.agent.env_factory import EnvFactory
from sem_fastgym.agent.evaluation import run_episode,enumerate_starts
import cv2
cv2.setNumThreads(1)

class Actor:
    def __init__(self,f,s):
        with np.load(out/('f%ds%d.npz'%(f,s)))as data:
            self.layers=[(data[f'w{i}'],data[f'b{i}']) for i in range(4)]
    def predict(self,obs,deterministic=True):
        assert deterministic and obs.shape==(47,)
        z=obs
        for w,b in self.layers[:3]:z=np.tanh(w@z+b)
        w,b=self.layers[-1]
        return int(np.argmax(w@z+b)),None

def run(m):
    i,seed=m['fold'],m['seed']
    ckpt=src/'cv5_plain47_64_64_32'/('seed%d'%seed)/('fold%d'%i)
    loaded=load_run(ckpt)
    factory=EnvFactory.from_loaded_run(loaded)
    cfg=factory.config
    base=Path(os.environ['KG_TRAIN'])
    from dataclasses import replace
    cfg=cfg.with_overrides(dataset_path=os.environ['SEM_DATA'],feature_tables_path=str(base/cfg.feature_tables_path),oob_tables_path=str(base/cfg.oob_tables_path))
    factory=replace(factory,config=cfg)
    env=factory.make_eval_env('val')
    startlist=enumerate_starts(env)
    assert set(k for k,_ in startlist)==set(m['val'])
    agent=Actor(i,seed)
    file=here/'results'/('fold%d_seed%d.csv.gz'%(i,seed))
    with gzip.open(file.with_suffix('.partial'),'wt',newline='')as f:
        wr=csv.writer(f)
        wr.writerow(['fold','seed','cap','volume','z_dac','x_dac','y_dac','steps','outcome','distance','actions'])
        for cap in (25,50):
            env.unwrapped.max_steps=cap
            for v,p in startlist:
                r=run_episode(agent,env,v,p,deterministic=True)
                assert r.steps<=cap and r.steps==len(r.actions)
                assert (r.outcome=='success')==(r.actions[-1]==0 and r.final_distance==0)
                wr.writerow([i,seed,cap,v,*p,r.steps,r.outcome,r.final_distance,bytes(r.actions).hex()])
    env.close()
    file.with_suffix('.partial').replace(file)
    return i,seed,len(startlist)

if __name__=='__main__':
    manifest=json.loads((here/'lock.json').read_text())
    for name,h in manifest['hashes'].items():
        assert hashlib.sha256((here/name).read_bytes()).hexdigest()==h
    (here/'results').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','5')))as pool:
        for record in pool.map(run,manifest['models']):print(record,flush=True)

