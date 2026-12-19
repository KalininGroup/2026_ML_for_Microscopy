"""Audit one archived fit. Never write into the parent experiment."""
import os,sys,inspect,platform
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,os.environ.get("PROBE_PARENT",str(here.parent/'Probe 325')))
from paths325 import *
from prepare import RestrictedGrid
import scipy, scipy.optimize as so
from scipy.optimize import _lbfgsb_py
V='vol_02'
src=inputs/V
def grid():
    g=RestrictedGrid(raw,V,cache_size=130)
    g.expected={tuple(int(k[a]) for a in 'zxy'):k['sha256'] for k in csvin(src/'recorded.csv') if k['role']!='excluded'}
    g.used=set()
    assert len(g.expected)==125 and set(g.expected)=={q for q in g.offsets() if not g.on_outer_layer(q)}
    return g
def check_parent():
    rows=(wd/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines()
    for line in rows:
        digest,name=line.split('  ',1)
        assert sha(wd/name)==digest,name
    assert sha(synth.__file__)=='5a27e99d86ad8ecd9d0460a2b828c0aa7e04ca1b47fd568ed7c4b22b418b11cc'
    assert sha(wd/'protocol.lock.json')=='61a51b08cc213e1d374d15a0f694d66cdba69f814466b93ec95d0fbb67024610'
    return len(rows)
def norm(x):return float(np.max(np.abs(x)))
def double(P,R,B,D,h):
    # Same Whittle likelihood as SEM-FASTGym oob_synth.py, with float64 arithmetic.
    assert P.dtype==B.dtype==R.dtype==np.float64
    def objective(x):
        theta=x[:3]
        n=float(np.exp(x[3]))
        S=np.maximum(R-n,0)
        dS=-(R>n).astype(float)
        abc=synth._abc(theta,h,D)
        alpha=synth._alpha(abc)
        loss=gn=0.
        ga=np.zeros_like(alpha)
        for i in range(0,len(P),synth._CHUNK):
            s=slice(i,i+synth._CHUNK)
            T=np.exp(-(alpha[s]@B))
            mu=S*T+n
            ratio=P[s]/mu
            loss+=np.log(mu).sum()+ratio.sum()
            r=(1-ratio)/mu
            ga[s]=-((r*S*T)@B.T)
            gn+=(r*(1+dS*T)).sum()
        gg=np.einsum("nj,njk->nk",ga,synth._alpha_jac(abc))
        grad=np.append(np.einsum("nk,nkt->t",gg,synth._abc_jac(theta,h,D)), gn*n)
        return float(loss/P.size),grad/P.size
    return objective
def derivative(f,x,R):
    gap=float(np.min(np.abs(np.log(R[R>0])-x[3])))
    steps=np.array([1e-5]*3+[min(1e-5,gap/3)])
    assert steps[-1]>0
    fd=np.array([(f(x+e)[0]-f(x-e)[0])/(2*t)for e,t in zip(np.diag(steps),steps)])
    val,g=f(x)
    return dict(loss=val,grad=g.tolist(),max_grad=norm(g),fd=fd.tolist(),fd_step=steps.tolist(),gap=gap,max_disagreement=norm(fd-g))
def main():
    report=dict(start=stamp(),versions=[platform.python_version(),scipy.__version__,np.__version__,cv2.__version__],
        solver=str(inspect.signature(_lbfgsb_py._minimize_lbfgsb)),protocol=sha(here/'Protocol.md'),
        refit=sha(__file__),original_manifest=sha(wd/'SHA256SUMS.txt'),files_verified=check_parent(),fits={})
    jwrite(here/'start.json',report)
    g=grid()
    saved=synth.GridFit.from_npz(src/'inner.npz')
    orig=so.minimize
    sols={}
    def run(name,fn,x0,**kwargs):
        trace=[]; indices=[]
        def logged(x):
            val,grad=fn(x)
            trace.append(dict(eval=len(trace)+1,accepted=0,x=x.tolist(),loss=val,gradient=grad.tolist(),max_grad=norm(grad)))
            return val,grad
        def cb(x):
            assert np.array_equal(x,trace[-1]['x'])
            trace[-1]['accepted']=1
            indices.append(len(trace))
        sol=orig(logged,x0,callback=cb,**kwargs)
        sols[name]=sol
        csvout(here/(name+'-trace.csv'),trace)
        assert sol.nfev==len(trace) and sol.nit==len(indices)
        val,grad=fn(sol.x)
        row=dict(success=bool(sol.success),status=int(sol.status),message=str(sol.message),iterations=int(sol.nit),evaluations=len(trace),
            accepted=indices,tail=len(trace)-(indices[-1] if indices else 1),x0=x0.tolist(),options=kwargs['options'],
            x=sol.x.tolist(),noise=float(np.exp(sol.x[3])),reported_loss=float(sol.fun),loss=val,max_grad=norm(grad),
            same_as_last_accepted=bool(np.array_equal(sol.x,trace[(indices[-1] if indices else 1)-1]['x'])))
        report['fits'][name]=row
        print(name,row,flush=True)
        return sol
    def intercept(fn,x0,**kw):
        base=run('original',fn,x0,**kw)
        kw['options']=dict(kw['options'],maxls=100)
        run('long',fn,x0,**kw)
        return base
    so.minimize=intercept
    try: fit=synth.fit_grid(g,exclude_outer=True)
    finally: so.minimize=orig
    assert g.used==set(g.expected) and saved.h==fit.h==-1
    assert np.array_equal(fit.theta,saved.theta) and fit.noise==saved.noise and fit.nll==saved.nll
    report.update(frames=len(g.used),handedness=fit.h,exact_original_reproduction=True)
    D=np.array([q for q in g.offsets()if any(q) and q in g.expected],float)
    assert len(D)==124
    center=g.image((0,0,0))
    R=synth._spectrum(center).ravel()[1:]
    P=np.stack([synth._spectrum(g.image(tuple(map(int,q)))).ravel()[1:] for q in D])
    B=synth._basis(center.shape).reshape(3,-1)[:,1:].copy(order='F')
    f=double(P,R,B,D,fit.h)
    fr=double(P.astype('f').astype(float),R,B.astype('f').astype(float),D,fit.h)
    x0=np.array(report['fits']['original']['x0'])
    opts=dict(method='L-BFGS-B',jac=True,options=dict(ftol=1e-13,gtol=1e-8,maxls=80,maxiter=300))
    run('rounded',fr,x0,**opts)
    run('full',f,x0,**opts)
    run('restart',f,sols['original'].x,**opts)
    for name,sol in sols.items():
        row=report['fits'][name]
        val,grad=f(sol.x)
        row.update(common_loss=val,common_max_grad=norm(grad))
        if name in ('original','full'): row['derivative']=derivative(f,sol.x,R)
        if name!='original':
            obj=fr if name=='rounded' else f
            alt=synth.GridFit(sol.x[:3].copy(),fit.h,float(np.exp(sol.x[3])),float(sol.fun),obj(np.r_[0.,0.,0.,sol.x[3]])[0],124,True)
            alt.theta[2]%=2*np.pi
            alt.to_npz(here/(name+'.npz'))
            row['sha256']=sha(here/(name+'.npz'))
    primary=report['fits']['full']
    report['passed']=bool(primary['success'] and np.isfinite(primary['common_loss']) and primary['common_max_grad']<1e-6 and primary['derivative']['max_disagreement']<1e-6)
    report['end']=stamp()
    jwrite(here/'fits.json',report)
    print('numerical gate',report['passed'],flush=True)
if __name__=='__main__':main()
