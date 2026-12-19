from benchmark import *
from baselines.deepfocus_style import build_model,augment,MAX_ITER
import time
def est(x):
    from mapfost.mapfost import est_aberr
    ok,_,r=est_aberr(list(x),[-1.,1.],pix_size_um=1.,num_aperture=1.,crop_size=(384,384),crop_ref=[0,0],test_ims_aligned=1)
    if ok is True and r is not None and np.isfinite(r.x).all():return list(map(float,r.x))
    return None
def map_job(v):
    x=np.load(D/'pairs'/f'{v}.npy')
    e=[est(q)for q in x]
    h,t=table(v);syn=raw(v);queries={}
    def request(p):
        key=tuple(int(i)-h for i in p)
        if key not in queries:queries[key]=est(np.stack([syn.frame((key[0]+s,*key[1:]))[0][2:386,2:386] for s in (-1,1)]))
        return queries[key]
    def fn(ep,cfg,rng):
        pos=ep.pos
        for _ in range(3):
            ep.acquire((pos[0]-1,*pos[1:]));ep.acquire((pos[0]+1,*pos[1:]))
            q=request(pos)
            if q is None:break
            target=ep.clip(np.array(pos)-np.round(np.append(q,1.)@cfg))
            if target==pos:break
            pos=ep.move(target)
        return pos
    if not (D/'map'/'cal.json').exists():
        (D/'map'/(v+'.json')).write_text(json.dumps(e))
    else:
        cfg=np.array(json.loads((D/'map'/'cal.json').read_text())[v])
        rows=[evaluate(t,v,s,'mapfost',cfg,j,fn=fn) for j,s in enumerate(sample(v))]
        save('map/'+v+'.csv',rows)
        (D/'map'/(v+'.queries')).write_text(json.dumps([dict(p=k,out=a)for k,a in queries.items()]))
    return v
def calibrate():
    cfg={}
    for f in FOLDS:
        X=[];Y=[];W=[]
        for v in f['train']:
            ests=json.loads((D/'map'/(v+'.json')).read_text())
            n=sum(q is not None for q in ests)
            for s,e in zip(brackets(v),ests):
                if e is not None:X.append(e+[1]);Y.append(s);W.append(n**-.5)
        w=np.array(W)[:,None]
        b,_,rank,_=np.linalg.lstsq(np.array(X)*w,np.array(Y)*w,rcond=None)
        assert rank==4
        for v in f['val']:cfg[v]=b.round(6).tolist()
        print(f['fold'],len(X),flush=True)
    (D/'map'/'cal.json').write_text(json.dumps(cfg))
def cnn(f):
    import torch
    torch.set_num_threads(1)
    seed=0;torch.manual_seed(seed)
    assert torch.cuda.is_available()
    model=build_model(2).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.5e-4)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    rng=np.random.default_rng(seed)
    xx=np.stack([np.load(D/'pairs'/f'{v}.npy',mmap_mode='r')for v in f['train']]).reshape(-1,2,384,384)
    yy=-np.array([brackets(v) for v in f['train']],dtype='float32').reshape(-1,3)
    model.train()
    losslog=[]
    for i in range(256):
        a=rng.integers(len(xx),size=8)
        x=torch.as_tensor(xx[a,None],device='cuda').float()/128.-1
        loss=(model(augment(x,gen))-torch.as_tensor(yy[a],device='cuda')).abs().mean()
        opt.zero_grad();loss.backward();opt.step();losslog.append(float(loss.detach()))
    target=D/'cnn'/str(f['fold'])
    torch.save(model.state_dict(),target.with_suffix('.pt'))
    target.with_suffix('.json').write_text(json.dumps(dict(train=f['train'],val=f['val'],loss=losslog)))
    model.eval()
    for v in f['val']:
        h,t=table(v);syn=raw(v);cache={}
        def fn(ep,cfg,rng):
            pos=ep.pos
            for _ in range(MAX_ITER):
                ep.acquire((pos[0]-1,*pos[1:]));ep.acquire((pos[0]+1,*pos[1:]))
                key=tuple(int(i)-h for i in pos)
                if key not in cache:
                    im=np.stack([syn.frame((key[0]+d,*key[1:]))[0][2:386,2:386]for d in (-1,1)])
                    with torch.no_grad():cache[key]=model(torch.as_tensor(im[None,None],device='cuda').float()/128.-1)[0].cpu().numpy()
                dest=ep.clip(np.array(pos)+np.round(cache[key]))
                if dest==pos:break
                pos=ep.move(dest)
            return pos
        save('cnn/'+v+'.csv',[evaluate(t,v,s,'deepfocus_pair',{},j,fn=fn)for j,s in enumerate(sample(v))])
    print('CNN',f['fold'],np.mean(losslog[-32:]),flush=True)
if __name__=='__main__':
    if 'smoke' in sys.argv:
        x=np.load(D/'pairs/vol_01.npy');start=time.time();print(est(x[0]),time.time()-start)
    else:
        lock()
        if 'map' in sys.argv:
            (D/'map').mkdir()
            with ProcessPoolExecutor(4)as pool:
                for p in (0,1):
                    for v in pool.map(map_job,VOLS):print(v,flush=True)
                    if not p:calibrate()
        if 'cnn' in sys.argv:
            (D/'cnn').mkdir()
            for f in FOLDS:cnn(f)

