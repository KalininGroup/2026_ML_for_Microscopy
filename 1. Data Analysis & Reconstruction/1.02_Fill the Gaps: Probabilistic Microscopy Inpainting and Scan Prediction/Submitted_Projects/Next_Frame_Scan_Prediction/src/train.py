"""Phase 2 training. usage: train.py name {sicm|stem|shared} minutes seed [base] [logmse|bnll] [bank]   (env LATTICE=1: lattice input channel; LATW: weight of the lattice loss)"""
from model import *; import time, json, os
from make_bank import prefill
name,mode,mins,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); base=int(sys.argv[5]) if len(sys.argv)>5 else 32; LOSS=sys.argv[6] if len(sys.argv)>6 else "logmse"; BANK=sys.argv[7] if len(sys.argv)>7 else None
LAT=bool(os.environ.get("LATTICE")); LATW=float(os.environ.get("LATW",0)); INC=5 if LAT else 4
torch.manual_seed(seed); rng=np.random.default_rng(seed); (ROOT/"models").mkdir(exist_ok=True)
mods={"sicm":["sicm"],"stem":["stem"],"shared":["sicm","stem"]}[mode]
B={k:[np.load(ROOT/f"data/bank_{BANK or k}_{n}.npy",mmap_mode="r") for n in ("gblmp" if LAT else "gblm")] for k in mods}
BS,CR=8,176
def batch(k):
    A=B[k]; ix=np.sort(rng.choice(len(A[0]),BS,replace=False)); i,j=rng.integers(0,25),rng.integers(0,81)
    out=[torch.from_numpy(np.asarray(a[ix,i:i+CR,j:j+CR],np.float32))[:,None].to(DEV) for a in A]
    if rng.random()<.5: out=[o.flip(2) for o in out]
    if rng.random()<.5: out=[o.flip(3) for o in out]
    if rng.random()<.3: out=[o.transpose(2,3) for o in out]        # image+mask+fills together, so line geometry stays consistent
    s=float(np.exp(rng.normal(0,.15))); d=float(rng.normal(0,.2)); out=[o*s+d for o in out[:3]]+[out[3]]+[o*s for o in out[4:]]
    return out
# fixed validation cases: official masks on validation scenes
VAL=[]
for sp in ([ "val"] if mode!="stem" else [])+(["stem_val"] if mode!="sicm" else []):
    for k in eval_subset(sp,5).key:
        g=images()[k].astype(float)
        for p,f in BENCH[::2]:
            m=bench_mask(k,g.shape,p,f,seed=77); x=np.where(m,0,g); VAL.append((sp,g,m,x,prepare(x,m)))
            if str(BANK).startswith("stemC"): g2=contaminate(g,np.random.default_rng(zlib.crc32((k+p).encode()))); x=np.where(m,0,g2); VAL.append(("stem_val+simulated clusters",g2,m,x,prepare(x,m)))
if LAT: VAL=[(sp,g,m,x,(*pre,lattice_in(x,m,pre[0]*pre[3]+pre[2],pre[3]))) for sp,g,m,x,pre in VAL]
def validate(net):
    R=[]
    for sp,g,m,x,pre in VAL:
        r,s,_=predict([net],x,m,sp.startswith("stem"),pre=pre); c=compute_metrics(g,r,m,s); R.append((sp,c["PSNR"],c["SSIM"],c["Pearson"],c["coverage_90"]))
    return pd.DataFrame(R,columns=["split","PSNR","SSIM","r","cov90"]).groupby("split").mean()
net=UNet(inc=INC,b=base).to(DEV); print(name,sum(p.numel() for p in net.parameters())/1e6,"M params",flush=True)
R=pd.DataFrame([(sp,)+tuple(compute_metrics(g,np.where(m,pre[0]*pre[3]+pre[2],g),m)[k] for k in ("PSNR","SSIM","Pearson")) for sp,g,m,x,pre in VAL],columns=["split","PSNR","SSIM","r"]).groupby("split").mean()
print("biharmonic pre-fill on the same cases\n",R.round(4),flush=True); ref=R.PSNR
opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4); ema={k:v.detach().clone() for k,v in net.state_dict().items()}
evalnet=UNet(inc=INC,b=base).to(DEV); t0=time.time(); best=-1e9; it=0; L=[]; lastv=t0; LR=1e-3
while True:
    fr=(time.time()-t0)/60/mins
    if fr>=1: break
    for q in opt.param_groups: q["lr"]=LR*min(1,(it+1)/300)*(.5*(1+np.cos(np.pi*fr))+.01)
    k=mods[0] if len(mods)==1 or rng.random()<.65 else mods[1]
    g,b,l,m,*q=batch(k); net.train(); mu,lv=net(torch.cat([make_input(b,l,m,float(k=="stem"))]+q,1))
    w=m/m.sum((1,2,3),keepdim=True).clamp(min=50)/BS
    e2=(g-mu)**2; c=m*mu+(1-m)*g; dr=g.amax((1,2,3),keepdim=True)-g.amin((1,2,3),keepdim=True)+1e-3
    if LOSS=="bnll":                                               # v1: beta-NLL (beta=0.5) + L1
        v=lv.exp(); rec=(w*.5*(e2/v+lv)*v.detach().sqrt()).sum()+(w*e2.sqrt()).sum(); var=0.; ws=.1
    else:                                                          # v2: per-image log-MSE (= PSNR) ; variance fitted by NLL on the detached mean
        rec=.5*torch.log((w*BS*e2).sum((1,2,3))/dr[:,0,0,0]**2+1e-7).mean(); var=(w*.5*(e2.detach()*torch.exp(-lv)+lv)).sum().mul(.2); ws=.5
    ss=ssim_loss(g,c,dr); loss=rec+var+ws*(ss*w[...,3:-3,3:-3]).sum()
    if LATW: loss=loss+LATW*lattice_loss(g,c,m)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); it+=1
    with torch.no_grad():
        dcy=min(.999,it/(it+50))
        for kk,vv in net.state_dict().items(): ema[kk].lerp_(vv,1-dcy) if vv.is_floating_point() else ema[kk].copy_(vv)
    if it%100==0: L.append(loss.item())
    if time.time()-lastv>150 or (time.time()-t0)/60>=mins:
        evalnet.load_state_dict(ema); s=validate(evalnet); lastv=time.time()
        score=float((s.PSNR-ref).mean()+20*(s.SSIM-R.SSIM).mean())
        print(f"it {it} {(time.time()-t0)/60:.1f}min loss {np.mean(L[-10:]):.4f} | "+" | ".join(f"{i}: PSNR {r.PSNR:.2f} SSIM {r.SSIM:.4f} r {r.r:.4f} cov90 {r.cov90:.3f}" for i,r in s.iterrows())+f" | score {score:.3f}",flush=True)
        if score>best: best=score; torch.save({"cfg":{"b":base,"inc":INC},"sd":ema,"it":it,"args":sys.argv[1:],"val":s.reset_index().to_dict("list")},ROOT/f"models/{name}.pt")
print("best",best,"iterations",it)
