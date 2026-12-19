"""Interpretable conditional-choice models for challenge 1.3."""
import argparse, csv, json, pickle
from pathlib import Path
import numpy as np
from scipy import ndimage, optimize, special, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["mean", "std", "dynamic_range", "median", "skew", "entropy",
         "gradient", "gradient_p90", "laplacian", "edge_fraction", "directionality",
         "low_frequency", "mid_frequency", "high_frequency", "spectral_peak"]

def describe(p):
    p = np.squeeze(np.asarray(p, dtype=float))
    if p.ndim != 2 or not np.isfinite(p).all():
        raise ValueError(f"Expected finite 2D patch, got {p.shape}")
    a = p - p.mean()
    scale = p.std() + 1e-12
    z = a / scale
    gy, gx = np.gradient(z)
    g = np.hypot(gx, gy)
    hist = np.histogram(z, bins=16, range=(-4, 4))[0] + 1e-12
    fy = np.fft.fftfreq(p.shape[0])[:, None]
    fx = np.fft.rfftfreq(p.shape[1])[None, :]
    power = np.abs(np.fft.rfft2(z * np.outer(np.hanning(p.shape[0]), np.hanning(p.shape[1]))))**2
    power[0,0] = 0
    f = np.hypot(fx, fy)
    energy = power.sum() + 1e-12
    return np.array([p.mean(), p.std(), np.percentile(p,95)-np.percentile(p,5),
      np.median(p), np.mean(z**3), stats.entropy(hist), g.mean(),
      np.percentile(g,90), np.abs(ndimage.laplace(z)).mean(), (g>1).mean(),
      abs(np.mean(gx**2)-np.mean(gy**2))/(np.mean(gx**2+gy**2)+1e-12),
      power[f<.12].sum()/energy, power[(f>=.12)&(f<.3)].sum()/energy,
      power[f>=.3].sum()/energy, power.max()/energy])

def transform(x, mean, scale, nonlinear):
    z = np.clip((x-mean)/scale, -8, 8)
    return np.concatenate([z,z*z], axis=-1) if nonlinear else z

def fit(x,y,lam):
    n,k,d=x.shape
    def objective(w):
        logits=x@w
        logp=logits-special.logsumexp(logits,axis=1,keepdims=True)
        loss=-logp[np.arange(n),y].mean()+lam*np.dot(w,w)/2
        prob=np.exp(logp)
        prob[np.arange(n),y]-=1
        grad=np.einsum("nk,nkd->d",prob,x)/n+lam*w
        return loss,grad
    result=optimize.minimize(objective,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":500})
    if not np.isfinite(result.fun): raise RuntimeError("Training failed")
    return result.x

def metrics(logits,y):
    rank=(logits>logits[np.arange(len(y)),y,None]).sum(1)+1
    # stable ranking for exact ties
    order=np.argsort(-logits,axis=1,kind="stable")
    rank=np.argmax(order==y[:,None],axis=1)+1
    logp=logits-special.logsumexp(logits,axis=1,keepdims=True)
    return dict(accuracy=float(np.mean(rank==1)), top3=float(np.mean(rank<=3)),
                mrr=float(np.mean(1/rank)), nll=float(-logp[np.arange(len(y)),y].mean()))

def load_file(path):
    # Only use organizer-supplied trusted pickle files, not unknown uploads.
    with open(path,"rb") as f: trace=pickle.load(f)
    steps=[trace[k] for k in sorted(trace)] if isinstance(trace,dict) else list(trace)
    X=np.stack([np.stack([describe(p) for p in s["patches"]]) for s in steps])
    y=np.array([int(s["selected_candidate"]) for s in steps])
    if not ((y>=0)&(y<X.shape[1])).all(): raise ValueError("Invalid candidate indices")
    return X,y,steps

def experiment(X,y,steps,out):
    n=len(y); t=int(.6*n); v=int(.8*n)
    if t<5 or v<=t or n<=v: raise ValueError("Trace is too short")
    mu=X[:t].mean((0,1)); sd=X[:t].std((0,1)); sd=np.where(sd>1e-12,sd,1)
    candidates=[]
    for nonlinear in (False,True):
        z=transform(X,mu,sd,nonlinear)
        for lam in (.001,.01,.1,1):
            w=fit(z[:t],y[:t],lam)
            candidates.append((metrics(z[t:v]@w,y[t:v])["nll"],nonlinear,lam))
    _,nl,lam=min(candidates)
    z=transform(X,mu,sd,nl)
    w=fit(z[:v],y[:v],lam)
    linear=transform(X,mu,sd,False)
    wl=fit(linear[:v],y[:v],.1)
    models={"mean_baseline":X[v:,:,0],"linear_reward":linear[v:]@wl,"selected_reward":z[v:]@w}
    scores={name:metrics(logit,y[v:]) for name,logit in models.items()}
    scores["uniform_random"]={"accuracy":1/X.shape[1],"top3":min(3,X.shape[1])/X.shape[1],"nll":float(np.log(X.shape[1]))}
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps({"train_validation_test":[t,v-t,n-v],"nonlinear":nl,"lambda":lam,"scores":scores},indent=2))
    names=NAMES+([name+"²" for name in NAMES] if nl else [])
    np.savez(out/"reward.npz",mean=mu,scale=sd,weights=w,nonlinear=nl,features=names)
    idx=np.argsort(np.abs(w))
    fig,ax=plt.subplots(figsize=(8, max(4,len(names)*.3))); ax.barh(np.array(names)[idx],w[idx]); ax.axvline(0,color="black",lw=.8); ax.set_xlabel("Reward coefficient (standardized features)"); fig.tight_layout(); fig.savefig(out/"reward_weights.png",dpi=160); plt.close(fig)
    logits=models["selected_reward"]; preds=logits.argmax(1)
    with (out/"heldout_predictions.csv").open("w") as f:
        writer=csv.writer(f); writer.writerow(["step_index","selected","predicted","correct"])
        writer.writerows((v+i,int(target),int(pred),int(target==pred)) for i,(target,pred) in enumerate(zip(y[v:],preds)))
    if steps:
        for i in [0]:
            patches=steps[v+i]["patches"]; fig,axes=plt.subplots(int(np.ceil(len(patches)/5)),5,figsize=(11,8),squeeze=False)
            for j,ax in enumerate(axes.flat):
                ax.axis("off")
                if j>=len(patches): continue
                ax.imshow(patches[j],cmap="gray"); lab=(" ACTUAL" if j==y[v+i] else "")+(" PRED" if j==preds[i] else "")
                ax.set_title(f"{j}: {logits[i,j]:.2f}{lab}",fontsize=8,color="darkgreen" if j==y[v+i] else "crimson" if j==preds[i] else "black")
            fig.tight_layout(); fig.savefig(out/"decision_example.png",dpi=150); plt.close(fig)
    return scores

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path); p.add_argument("--out",type=Path,default=Path("results_forensics")); p.add_argument("--smoke",action="store_true"); args=p.parse_args()
    if args.smoke:
        rng=np.random.default_rng(42); X=rng.normal(size=(100,20,len(NAMES))); y=(X[:,:,1]+.5*X[:,:,6]).argmax(1)
        print(experiment(X,y,None,args.out/"synthetic_smoke")); return
    if args.data is None: p.error("--data required")
    files=sorted(args.data.rglob("*decision_trace*.pkl"))
    if not files: raise FileNotFoundError("No organizer decision trace .pkl files found")
    all_scores={}
    for file in files:
        X,y,steps=load_file(file); print(file.name,X.shape,flush=True)
        all_scores[file.stem]=experiment(X,y,steps,args.out/file.stem)
    (args.out/"all_metrics.json").write_text(json.dumps(all_scores,indent=2))
    print(json.dumps(all_scores,indent=2))
if __name__=="__main__": main()
