from study import *
from baselines import imitation as im
from sem_fastgym.agent.config import RunConfig
from sem_fastgym.agent.env_factory import EnvFactory
from sem_fastgym.agent.evaluation import run_episode,enumerate_starts
import torch,time,gc
def train(f,aug,smoke=False):
    k=f['fold'];cfg=RunConfig.load(K/'configs/cv5_plain47_64_64_32.json')
    cfg=cfg.with_overrides(dataset_path=str(DATA),fold=k,val_grids=tuple(f['val']),spatial_aug=None,synthetic_tables_path=None)
    if aug:
        from sem_fastgym.feature_aug import measure_log_response
        per=[measure_log_response(cfg.feature_tables_path,f['train'],channel=c)for c in range(2)]
        cfg=cfg.with_overrides(spatial_aug={'contrast_sd':[float(v['contrast_sd'])for v in per],'noise_sd':[float(v['noise_sd'])for v in per]},synthetic_tables_path=f'outputs/synthetic_tables/cv5_lmin_ptot/fold{k}')
    factory=EnvFactory.from_explicit_split(cfg,train=f['train'],val=f['val'])
    val=factory.make_eval_env('val')
    if aug:
        train_env,real=im.augmented_train_env(factory,0)
    else:train_env=factory.make_eval_env('train')
    b=train_env.unwrapped
    rng=np.random.default_rng(202612)
    def draw(ids,n):
        starts=[]
        for i in range(n):
            key=str(rng.choice(ids));g=b.grids[key];starts.append((key,tuple(int(rng.choice(v)) for v in (g.z_vals,g.x_vals,g.y_vals))))
        return starts
    starts=draw(sorted(f['train']),1024)
    if aug:starts+=draw(sorted(set(b.grids)-set(f['train'])),1024)
    assert not set(x[0]for x in starts)&set(f['val'])
    model=im.Policy(int(np.prod(train_env.observation_space.shape)),int(train_env.action_space.n),0)
    if smoke:
        obs,y=im.collect(train_env,starts[:2])
        print(k,aug,obs.shape,flush=True);return
    label='imitation_dagger'+('_aug'if aug else '')
    path=D/'dagger'/f'{label}_{k}'
    logs=[]
    for r in range(3):
        q,a=im.collect(train_env,starts,None if r==0 else model)
        X=q if not r else np.concatenate([X,q])
        Y=a if not r else np.concatenate([Y,a])
        acc=model.fit(X,Y,10,r)
        logs.append([r,len(Y),acc])
        print(label,k,r,len(Y),acc,flush=True)
    torch.save(model.net.state_dict(),path.with_suffix('.pt'))
    path.with_suffix('.json').write_text(json.dumps(dict(log=logs,train=f['train'],val=f['val'],starts=starts)))
    rows=[]
    for v in f['val']:
        grid=val.unwrapped.grids[v];axes=[grid.z_vals,grid.x_vals,grid.y_vals]
        val.unwrapped.max_steps=25
        for s in sample(v):
            start=tuple(int(axis[len(axis)//2+u])for axis,u in zip(axes,s))
            r=run_episode(model,val,v,start)
            pt=np.array(s);ext=False;paid=1;stopped=False
            for action in r.actions:
                if action==0:stopped=True;break
                if paid>=25:break
                paid+=1;pt[(action-1)//4]+=(-2,-1,1,2)[(action-1)%4]
                ext |= bool(max(abs(pt))>len(axes[0])//2)
                if max(abs(pt))>len(axes[0])//2+2:break
            ok=int(stopped and not pt.any())
            assert ok==int(r.is_success),(r,pt)
            rows.append(dict(v=v,name=label,z=s[0],x=s[1],y=s[2],native=int(r.is_success),requests=r.steps,charged=paid,exact=ok,strict=int(ok and not ext),actions='.'.join(map(str,r.actions))))
    save('dagger/'+path.name+'.csv',rows)
if __name__=='__main__':
    torch.set_num_threads(1)
    import sem_fastgym.env as env
    import functools
    _grids=functools.lru_cache(maxsize=1)(env.build_grids)
    env.build_grids=lambda path:dict(_grids(path))
    os.chdir(N/'upstream')
    if 'smoke' in sys.argv:
        for a in [False,True]:train(FOLDS[0],a,True)
    else:
        lock();(D/'dagger').mkdir()
        for f in FOLDS:
            for a in [False,True]:
                train(f,a);gc.collect()

