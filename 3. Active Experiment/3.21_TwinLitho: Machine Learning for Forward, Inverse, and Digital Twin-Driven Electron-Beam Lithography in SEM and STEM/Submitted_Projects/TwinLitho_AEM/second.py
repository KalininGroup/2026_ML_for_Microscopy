from evaluate import *
from pathlib import Path
out=Path('second');out.mkdir(exist_ok=True)
nom=TwinLitho(Process(dx=2,dy=-1))
shifted=TwinLitho(Process(dx=4,dy=0,gain=.87,core=1.35))
rng=np.random.default_rng(99147)
draws=[Process(core=rng.uniform(.85,1.45),gain=rng.uniform(.82,1.18),dx=int(rng.integers(0,5)),dy=int(rng.integers(-3,2))) for _ in range(12)]
def project(a,b):
    lo=a.amin((2,3),keepdim=True)-4
    hi=a.amax((2,3),keepdim=True)
    for _ in range(24):
        mid=(lo+hi)/2
        more=(a-mid).clamp(0,4).mean((2,3),keepdim=True)>b
        lo=torch.where(more,mid,lo);hi=torch.where(more,hi,mid)
    return (a-hi).clamp(0,4)
def refine(raw,budget,t):
    b=torch.tensor(budget,dtype=torch.float32)[:,None,None,None]
    x=torch.tensor(t[:,None],dtype=torch.float32)
    y=project(torch.tensor(raw[:,None],dtype=torch.float32),b)
    z=y.clone().requires_grad_()
    opt=torch.optim.Adam([z],lr=.16)
    p=torch.tensor([[1.1,1,2,-1]]*len(t))
    for k in range(35):
        e=sim(z,p)
        q=torch.sigmoid(15*(e-1))
        loss=1-(2*(x*q).sum((2,3))+1)/((x+q).sum((2,3))+1)
        # Encourage an exposure margin and tolerance of a mild blur change
        q2=torch.sigmoid(12*(sim(z,torch.tensor([[1.22,.93,2,-1]]*len(t)))-1))
        loss=loss+.6*(1-(2*(x*q2).sum((2,3))+1)/((x+q2).sum((2,3))+1))
        opt.zero_grad();loss.sum().backward();opt.step()
        with torch.no_grad():z.copy_(project(z,b))
    return z.detach()[:,0].double().numpy()
ck=torch.load('best.pt',weights_only=True,map_location='cpu')
net=UNet();net.load_state_dict(ck['state']);net.eval()
rows=[]
for group in ['fresh']:
    ids=[(f,i) for f in ['lines','dots','rings','bowtie'] for i in (range(900,912) if group=='fresh' else range(200,208) if f=='bowtie' else range(100,104))]
    t=np.stack([geometry(*key) for key in ids])
    with torch.inference_mode(): raw=np.stack([predict(net,m,ck['scale']) for m in t])
    phys=np.stack([nom.inverse(m)[0] for m in t])
    b=phys.mean((1,2))
    scaled=raw*(b/raw.mean((1,2)))[:,None,None]
    plans={'Physics':phys,'Original':raw,'Scaled':scaled,'PhysicsPlus':refine(phys,b,t)}
    for method,ds in plans.items():
        assert ds.min()>=0 and ds.max()<=4
        if method!='Original':assert np.max(abs(ds.mean((1,2))-b))<1e-6
    np.savez_compressed(out/(group+'.npz'),target=t,ids=[f+'_'+str(i) for f,i in ids],**plans)
    for i,(f,seed) in enumerate(ids):
        conds=[('Fresh nominal',nom)]+[('Random',TwinLitho(p)) for p in draws] if group=='fresh' else ([('Bowties',nom)] if f=='bowtie' else [('Held-out',nom),('Shift',shifted)])
        for j,(split,model) in enumerate(conds):
            p=model.process
            for method,ds in plans.items():
                e=model.forward(ds[i]);m=e>=1
                rows.append(dict(split=split,family=f,seed=seed,trial=j,core=p.core,gain=p.gain,dx=p.dx,dy=p.dy,method=method,budget=b[i],dose=ds[i].mean(),peak=e.max(),empty=int(not m.any()),**metrics(m,t[i],.5)))
    print(group,len(rows),flush=True)
with open(out/'scores.csv','w',newline='') as file:
    w=csv.DictWriter(file,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
with open(out/'summary.csv','w',newline='') as file:
    w=csv.writer(file);w.writerow(['split','method','N','IoU','Dice','mean_dose','empty','contour_nm_defined_only'])
    for s in dict.fromkeys(r['split'] for r in rows):
        for method in plans:
            a=[r for r in rows if r['split']==s and r['method']==method]
            def avg(k):return round(float(np.nanmean([r[k] for r in a])),6)
            line=[s,method,len(a),avg('IoU'),avg('Dice'),avg('dose'),sum(r['empty'] for r in a),avg('edge_nm')]
            print(line);w.writerow(line)

