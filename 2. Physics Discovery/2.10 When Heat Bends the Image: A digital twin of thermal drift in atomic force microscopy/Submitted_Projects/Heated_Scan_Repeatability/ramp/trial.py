from pathlib import Path as P
import sys,time
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,rescan15 as a,ramp20 as detect
import numpy as np
PLAN=g.read(P(__file__).parent/'rampcheck20.json')
SEVERITY=np.array([0.,*([.10,.25,.50]*4)])
CONTACT=np.r_[-1,np.repeat([0,8,27,35],3)]
METHOD=('point','common','signed')
def response(m,clock,scale):
    """Construct independent matched first-ramp trajectories by eigenmode convolution."""
    from scipy.signal import lfilter
    net=m['n'];inv=1/np.sqrt(net.C)
    t=np.arange(1,21,dtype=float)
    values=[]
    for idx,loss in zip(CONTACT,SEVERITY):
        H=net.H.copy();heater=net.S.copy()
        if idx>=0:
            H[idx,idx]-=net.S[idx]*loss
            heater[idx]*=1.-loss
        modes,V=np.linalg.eigh(H*inv[:,None]*inv)
        U=inv[:,None]*V
        active=(scale*heater[:36])@U[:36]
        y=clock[:,None,None]*t[None,:,None]*modes[None,None,:]
        A=.5*active[:,None,:]*t[None,:,None]*(1.+np.expm1(-y)/y)/modes
        raw=A@U[m['ids']].T
        for c,lag in enumerate(a.ph.LAG):
            alpha=np.exp(-1./lag)
            raw[:,:,c]=lfilter([1.-alpha],[1.,-alpha],raw[:,:,c],axis=1)
        values.append(raw)
    return np.stack(values,axis=1)
def first(gate,y,eps):
    x=detect.predict(gate,y,error_K=eps)
    return np.stack([x[k]for k in METHOD],axis=-1)
def analyse(Y,W):
    n=W.shape[1];result=[];effect=[]
    assert Y.shape==(2,n,13,3) and np.all((Y>=1)&(Y<=21))
    for r,e in enumerate((1,3)):
        alarms=Y[r]
        for loss in (0.,.1,.25,.5):
            keep=SEVERITY==loss
            tick=alarms[:,keep,:]
            for j,label in enumerate(METHOD):
                x=tick[:,:,j]
                result.append(dict(error_mK=e,loss=loss,method=label,n=n,episodes=x.size,
                 by1=int((x<=1).sum()),by5=int((x<=5).sum()),by20=int((x<=20).sum()),
                 miss=int((x>20).sum()),worst_by5=float((x<=5).mean(0).min()),
                 seconds_censored_20=float(x.clip(max=20).mean())))
            if loss>0:
                z=(tick<=5).mean(1)
                for q in (0,1):
                    d=z[:,2]-z[:,q];lo,hi=np.quantile((W@d)/n,[.025,.975])
                    effect.append(dict(error_mK=e,loss=loss,vs=METHOD[q],gain=float(d.mean()),lo=float(lo),hi=float(hi),
                        better=int((d>0).sum()),tied=int((d==0).sum()),worse=int((d<0).sum())))
    key=next(k for k in effect if k['vs']=='common'and k['loss']==.25 and k['error_mK']==3)
    healthy=int((Y[:,:,0,:]<=20).sum())
    return result,effect,dict(primary=key,all_healthy_flags=healthy,pass_gate=bool(key['lo']>.1 and not healthy),
        upper95_if_zero=1.-.05**(1./n),n=n)
def run():
    g.start('trial');d=g.OUT;before=g.cpu();m=a.setup();gate=detect.prepare(m,bins=8,lp=True)
    setup=g.cpu()-before
    g.to_npz(d/'fixed.npz',W=gate.W,rates=gate.rates)
    print('contrasts fixed',g.sha(d/'fixed.npz'),setup,flush=True)
    g.live()
    gen=np.random.default_rng(PLAN['seed']);n=PLAN['n']
    clock=gen.uniform(.95,1.05,n)
    multipliers=gen.uniform(.95,1.05,(n,36))
    perturb=gen.uniform(-1,1,(n,20,4))
    clean=response(m,clock,multipliers)
    start=g.cpu();outputs=[]
    for eps in [.001,.003]:
        g.live()
        y=clean+eps*perturb[:,None]
        out=first(gate,y,eps);outputs.append(out)
        for nread in [1,5,11]:
            cut=first(gate,y[:4,:,:nread],eps)
            assert np.array_equal(cut,np.where(out[:4]<=nread,out[:4],21))
    Y=np.stack(outputs);timing=g.cpu()-start
    W=np.random.default_rng(PLAN['bseed']).multinomial(n,np.full(n,1/n),size=PLAN['resamples'])
    assert W.max()<=255
    g.to_npz(d/'data.npz',clock=clock,multipliers=multipliers,contact=CONTACT,loss=SEVERITY,clean=clean,perturb=perturb,
        outputs=Y,weights=W.astype('u1'),W=gate.W,rates=gate.rates,H=m['n'].H,C=m['n'].C,S=m['n'].S,lags=a.ph.LAG)
    outcomes,effects,summary=analyse(Y,W)
    summary.update(solved=int(gate.solved),setup_cpu=setup,predict_and_check_cpu=timing)
    g.table(d/'outcomes.csv',outcomes);g.table(d/'comparisons.csv',effects);g.save(d/'summary.json',summary)
    g.seal(d/'trial.sha256',[d/f for f in ('data.npz','fixed.npz','outcomes.csv','comparisons.csv','summary.json')])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('ramp ready')
    else:run()
