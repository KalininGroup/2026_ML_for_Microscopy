"""Single local development or confirmation panel. No external data or instruments."""
import sys,json,hashlib,csv,os,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
from spec7 import PLAN
import numpy as np
import world12 as env,detect12 as detector,design12 as design,guard as g
from commit6 import digest
from casebook import policy_set,key
from evaluate12 import analyze
def run():
    g.start('trial');out=g.OUT
    train,calib,test=[PLAN[k]for k in ('train','calibrate','test')]
    assess=train+calib;N=assess+test;laws=PLAN['laws'];nl=len(laws);arms=PLAN['arms'];na=len(arms)
    menu=policy_set(P('plans.json'));prior=dict(np.load('priors.npz',allow_pickle=False))
    X=np.zeros((N,na,nl,5,detector.P));R=np.zeros((N,na,nl,5))
    values=np.full((N,na,nl,4,len(detector.ALL)),-1.e8)
    invalid=np.zeros((N,na,nl),bool)
    look=np.full((N,na,4),999,int); first=np.full((N,na,nl),999,int)
    lead=np.full((N,na,4),-1.);rows=np.zeros((N,na,4),int);ann=np.zeros(N,int);early=np.zeros(N,int);law=np.zeros(N,int);prior_s=np.zeros(na);batch_s=np.zeros(na);maximum=np.zeros(na);prices=np.zeros((N,na,4));kept={};assay=[]
    t0=time.time()
    with (out/'ledger.jsonl').open('x')as fp:
        for i in range(N):
            if i%8==0:g.live();print('case',i,N,'cpu',round(g.cpu(),3),'time',round(time.time()-t0,2),flush=True)
            stratum=('severe' if i%2==0 else 'transfer') if train<=i<assess else None
            w=env.world(i,stratum);ann[i]=w['ann']
            early[i]=w['onset'];law[i]=int(w['cond'].startswith('transfer'))
            tag=key(w['code'],w['ann']);params={k[len(tag)+1:]:v for k,v in prior.items()if k.startswith(tag+'_')}
            base=next(a for a in menu[tag]if a.name=='fan3.4.hybrid').path
            priors={};use=laws if i>=assess else (laws[:5] if i>=train else ['clean'])
            rowrec=[];keep=i-assess in PLAN['keep']
            for u,spec in enumerate(arms):
                path=design.clock(spec,base,ann[i]);kind=spec[-1]
                prices[i,u]=design.verify(path,kind)
                visits=path.visits();q=len(visits)-1
                lead[i,u,:q],rows[i,u,:q]=design.action(path)
                look[i,u,:q]=[v.release for v in visits[1:]]
                if path not in priors:
                    before=g.time.process_time()
                    priors[path]=detector.priors(path,w['ann'],w['sensor'],params)
                    prior_s[u]=max(prior_s[u],g.time.process_time()-before)
                common=env.raw(w,path,kind)
                hs={}
                for b,name in enumerate(use):
                    survey,obs,affect=env.alter(w,path,kind,common,name)
                    first[i,u,b]=affect
                    if b and all(np.array_equal(z,x)for z,x in zip(obs,common)) and np.array_equal(survey,w['survey']):
                        values[i,u,b]=values[i,u,0];X[i,u,b]=X[i,u,0];R[i,u,b]=R[i,u,0];invalid[i,u,b]=invalid[i,u,0]
                    else:
                        result,features,rates,bad,peak=detector.score(path,kind,survey,obs,priors[path])
                        values[i,u,b,:q,:len(detector.BASIC)]=result
                        X[i,u,b,:q+1]=features;R[i,u,b,:q+1]=rates;invalid[i,u,b]=bad;maximum[u]=max(peak,maximum[u])
                    if name not in ('tilt','preexisting','clean','quiet_lag','quiet_bias','quiet_biaslag','jump_quiet'):
                        before=look[i,u]<affect
                        control={'bias_reset':3,'biaslag_ramp':4}.get(name,2 if name.startswith('lag_')else 0)
                        assert np.array_equal(values[i,u,b,before],values[i,u,control,before]),(b,i,name,spec,control)
                    hs[name]=digest(dict(survey=survey,**{str(j):z for j,z in enumerate(obs)}))
                    if keep:
                        kept[f'v{u}_{b}']=np.concatenate([survey.ravel(),*obs])
                rowrec.append(hs)
            if keep:
                np.savez_compressed(out/f'raw-{i-assess}.npz',sensor=w['sensor'],**w['truth'],**kept);kept={}
            print(json.dumps(dict(i=i,program=w['code'],announcement=w['ann'],condition=w['cond'],onset=int(early[i]),sensor=digest(dict(sensor=w['sensor'])),truth=digest(w['truth']),samples=rowrec,
                   readings=digest(dict(f=X[i,:,0],y=R[i,:,0]))),sort_keys=True),file=fp)
    for j,spec in enumerate(arms):
        q=int((look[0,j]!=999).sum());assert all((look[:,j]!=999).sum(1)==q)
        f=X[:,j,:,:q+1];r=R[:,j,:,:q+1]
        extra,fit=detector.fill(f,r,~invalid[:,j],train)
        t1=time.perf_counter()
        _=detector.fill(f[:train],r[:train],~invalid[:train,j],train,fit)
        batch_s[j]=(time.perf_counter()-t1)/(train*nl)
        values[:,j,:,:q,len(detector.BASIC):]=extra
        for prefix,model in enumerate(fit):
            if j in PLAN.get('export',[]):np.savez_compressed(out/('fit-%d-%d.npz'%(j,prefix+1)),**model)
    # Store only clean setup/calibration and all assessment predictions.
    np.savez_compressed(out/'reference.npz',clean_features=X[:assess,:,0],clean_rates=R[:assess,:,0],
        assess_features=X[assess:,0],assess_rates=R[assess:,0])
    x=dict(tune=values[train:assess,:,:5],family_cal=law[train:assess],lead=lead[assess:],next_row=rows[assess:],ann=ann[assess:],test=values[assess:],valid=~invalid[assess:],valid_cal=~invalid[train:assess,:,:5],
        release=look[assess:],first=first[assess:],onset=early[assess:],family=law[assess:],prices=prices[assess:],
        max_s=maximum,prior_s=prior_s,batch_s=batch_s,arms=[s[0]for s in arms],methods=detector.ALL,laws=laws)
    assert np.isfinite(values).all()
    np.savez_compressed(out/'outcomes.npz',**x)
    g.seal(out/'raw.sha256',[out/'ledger.jsonl',*out.glob('*.npz')])
    print("scoring",g.cpu(),flush=True);files=analyze(x,out,PLAN)
    g.save(out/'half-models.json',detector.HALF_COUNT);files.append(out/'half-models.json')
    g.seal(out/'trial.sha256',[out/'raw.sha256',*files]);g.live()
