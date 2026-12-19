"""Run one closed-loop episode on the offline digital twin. No hardware connections."""
from pathlib import Path
import argparse,sys,os,json
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume',default='vol_01')
    parser.add_argument('--start',type=int,nargs=3,metavar=('Z','X','Y'),help='omit to sample uniformly')
    parser.add_argument('--seed',type=int,default=325)
    parser.add_argument('--cap',type=int,choices=(25,50),default=25)
    parser.add_argument('--policy',choices=('learned','date','learned_axis','lmin_quad','once'),default='learned')
    args=parser.parse_args()
    if not os.environ.get('SEM_DATA'):raise SystemExit('Set SEM_DATA to the extracted dataset folder.')
    up=root.parent/'benchmark/screen/evidence/upstream'
    os.environ['KG_UP']=str(up)
    os.environ['NATIVE_WORK']=str(root)
    sys.path[:0]=[str(root),str(up)]
    from signals import FOLDS,DATESPLIT,one,np,DATA
    from sem_fastgym import SEMFastGym
    from controller import control
    from check_raw import MAP
    from replay import Exit
    from run import models_for
    v=args.volume
    split=next((f for f in (DATESPLIT if args.policy=='date' else FOLDS) if v in f['val']),None)
    if split is None:raise SystemExit('Select vol_01 through vol_40.')
    if args.policy=='date':
        with np.load(root/'models'/('fold%d.npz'%split['fold']))as m:
            assert set(m['train'])==set(split['train'])
            models=[dict(m)]
    else:models=models_for(v,split['fold'])
    mode='discrete13' if args.policy=='learned_axis' else 'delta_box'
    env=SEMFastGym(DATA,volume_id=v,max_steps=args.cap,open_world_margin=2,action_mode=mode)
    frame,_=env.reset(seed=args.seed,options={} if args.start is None else {'start':tuple(args.start)})
    log=[]
    def request(d):
        if mode=='discrete13':
            k=next(i for i,t in enumerate(d) if t)
            act=MAP[k,d[k]]
        else:act=np.array([i/2 for i in d]+[-1],np.float32)
        im,_,done,timeout,_=env.step(act)
        log.append(list(d))
        print(f'{len(log)+1:02d}   {d}',flush=True)
        if done or timeout:raise Exit()
        return one(im)
    try:
        try:
            reason=control(one(frame),request,args.cap,'learned' if args.policy=='date' else args.policy,models)
            env.step(0 if mode=='discrete13' else np.array([0,0,0,1],np.float32))
        except Exit:reason='episode_ended'
        print(json.dumps(dict(volume=v,policy=args.policy,holdout=split['fold'],requests=env.sim.steps,
            outcome=env.sim.result.outcome,reason=reason,final_distance=env.sim.result.final_distance)))
    finally:env.close()

