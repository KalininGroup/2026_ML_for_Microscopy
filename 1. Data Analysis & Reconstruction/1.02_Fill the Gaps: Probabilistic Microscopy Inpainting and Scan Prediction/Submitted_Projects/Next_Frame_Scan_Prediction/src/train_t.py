"""Phase 5: fine-tune the single-frame SICM model with the previous frame as extra input.
usage: train_t.py name init_model minutes seed"""
from model import *; import time
name,init,mins,seed=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); torch.manual_seed(seed); rng=np.random.default_rng(seed)
c=torch.load(ROOT/f"models/{init}.pt",map_location=DEV,weights_only=True); base=c["cfg"]["b"]; net=UNet(inc=6,b=base).to(DEV); sd=c["sd"]; k="d.0.0.weight"
sd[k]=torch.cat([sd[k],torch.zeros(sd[k].shape[0],2,3,3,device=DEV)],1); net.load_state_dict(sd)      # new channels start at zero = single-frame model
B=[np.load(ROOT/f"data/bank_temporal_{n}.npy",mmap_mode="r") for n in "gblmp"]; N=len(B[0]); HO=np.arange(N-200,N); BS,CR=8,176
def batch(ix,aug=True):
    i,j=(int(rng.integers(0,25)),int(rng.integers(0,81))) if aug else (12,40); o=[torch.from_numpy(np.asarray(a[np.sort(ix),i:i+CR,j:j+CR],np.float32))[:,None].to(DEV) for a in B]
    if aug and rng.random()<.5: o=[q.flip(2) for q in o]
    if aug and rng.random()<.5: o=[q.flip(3) for q in o]
    return o
def fwd(n,o,drop):
    g,b,l,m,p=o; v=(torch.rand(len(g),1,1,1,device=DEV)>=drop).float().expand_as(p); return n(torch.cat([make_input(b,l,m,0.),(p-b)*v,v],1))
def lossf(o,mu,lv):
    g,b,l,m,p=o; n=m.sum((1,2,3)).clamp(min=50); e2=(g-mu)**2; dr=g.amax((1,2,3),keepdim=True)-g.amin((1,2,3),keepdim=True)+1e-3; w=m/n[:,None,None,None]/len(g)
    return .5*torch.log((m*e2).sum((1,2,3))/n/dr[:,0,0,0]**2+1e-7).mean()+.2*(w*.5*(e2.detach()*torch.exp(-lv)+lv)).sum()+.5*(ssim_loss(g,m*mu+(1-m)*g,dr)*w[...,3:-3,3:-3]).sum()
ema={k:v.detach().clone() for k,v in net.state_dict().items()}; ev=UNet(inc=6,b=base).to(DEV); opt=torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=1e-4); t0=time.time(); it=0; last=0
while True:
    fr=(time.time()-t0)/60/mins
    if it%500==0 or fr>=1:       # monitor only (same scenes as training): with vs without the previous frame
        ev.load_state_dict(ema); ev.eval()
        with torch.no_grad():
            r=[]
            for d in (0.,1.1):
                q=[]
                for s in range(0,200,8):
                    o=batch(HO[s:s+8],False); mu,_=fwd(ev,o,d); g,m=o[0],o[3]; dr=g.amax((1,2,3))-g.amin((1,2,3))+1e-3; q+=(-10*torch.log10((m*(g-mu)**2).sum((1,2,3))/m.sum((1,2,3)).clamp(min=1)/dr**2)).tolist()
                r.append(np.mean(q))
        print(f"it {it} {fr*mins:.1f}min  monitor PSNR with prev {r[0]:.2f}  without {r[1]:.2f}",flush=True); torch.save({"cfg":{"b":base,"inc":6},"sd":ema,"it":it,"args":sys.argv[1:]},ROOT/f"models/{name}.pt")
    if fr>=1: break
    for q in opt.param_groups: q["lr"]=5e-4*min(1,(it+1)/200)*(.5*(1+np.cos(np.pi*fr))+.01)
    net.train(); o=batch(rng.choice(N-200,BS,replace=False)); mu,lv=fwd(net,o,.25); loss=lossf(o,mu,lv); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); it+=1
    with torch.no_grad():
        for kk,vv in net.state_dict().items(): ema[kk].lerp_(vv,.002) if vv.is_floating_point() else ema[kk].copy_(vv)
