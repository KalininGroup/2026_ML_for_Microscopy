"""Profile the material after masking measured peaks. See PEAKS.md."""
from score import (np,Path,json,argparse,functools,concurrent,engine,Library,load_panel,
               select,make_search,PANELS,dump,time)
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from stripe_stats import ARMS,summarize

def mask(panel,cond,small=False):
    p=load_panel(*PANELS[panel])
    b,g,X,v=select(p)
    S=make_search(p,b,g)
    if small:
        S.shifts=S.shifts[2::36];S.variants=S.variants[1::6]
        S.maps=S.maps[2::55];S.nu_cols=S.nu_cols[2::55]
    assert S.poly_deg==1 and X.shape==(len(b),len(v))
    strict=cond=='strict'
    jump=10 if strict else 8
    width=1.5 if strict else 2
    pr=.1 if strict else .05
    j=np.floor(10*v+.5).astype(int)
    bins=np.unique(j)
    peak={}
    for i in bins:
        y=X[:,j==i].mean(1)
        if cond!='raw':y=y-S.Q@(S.Q.T@y)
        u=gaussian_filter1d(y,1.5/np.median(np.diff(b)))
        m=find_peaks(u,prominence=pr*np.ptp(u))[0]
        m=m[(b[m]>=b[0]+2-1.e-6)&(b[m]<=b[-1]-2+1.e-6)]
        if len(m):peak[i]=float(b[m[u[m].argmax()]])
    peaks=np.ones_like(X.T,dtype=bool);kind=np.zeros(len(j),dtype=np.int32)
    pairs=[i for i in peak if i+1 in peak and abs(peak[i]-peak[i+1])>=jump-1.e-6]
    for i,position in peak.items():
        t=(2 if (i in pairs or (i-1) in pairs) else
           1 if abs(position)<=4.+1.e-6 else 3 if abs(position)>6.+1.e-6 else 0)
        if t:
            peaks[j==i]=abs(b-position)>width+1.e-6
            kind[j==i]=t
    if cond=='displaced':
        kind=np.roll(kind,len(j)//3)
        peaks=np.roll(peaks,len(j)//3,axis=0)
    assert np.min(peaks.sum(1))>=8 and np.all(peaks[kind==0])
    counts=[int((~peaks[kind==k]).sum()) for k in (1,2,3)]
    meta={'panel':p['key'],'condition':cond,'counts':counts,'events':len(pairs),
          'columns':[int((kind==k).sum()) for k in range(4)],
          'total':int(X.size),'bins':len(bins),'maxima':len(peak),'width':width,
          'prominence':pr,'jump':jump,'instrument':S.describe()}
    return S,X,peaks,kind,meta

@functools.lru_cache(maxsize=1)
def kernel():
    import cupy
    return cupy.RawKernel(Path(__file__).with_name('stripe.cu').read_text(),'stripe')
def setup(xp,S,X,mask,kind):
    # First remove the global linear space. Projecting it out again in
    # each surviving mask gives the same residual as fitting to raw data.
    y=engine.prep_maps(X[None],S.Q)[0]
    W=mask.astype(float)
    q0=W/np.sqrt(W.sum(1,keepdims=True))
    q1=W*S.bias
    q1-=q0*(q0*q1).sum(1,keepdims=True)
    q1/=np.linalg.norm(q1,axis=1,keepdims=True)
    d=y*W
    d-=q0*(d*q0).sum(1,keepdims=True)+q1*(d*q1).sum(1,keepdims=True)
    mat=np.vstack((y,d,q0,q1))
    return list(map(xp.asarray,(mat,W,(d*d).sum(1,keepdims=True),kind,S.bias,S.Q,S.shifts)))
def evaluate(xp,lib,i,S,tensors):
    mat,W,w,kind,b,Q,sh=tensors
    nu=lib.items[i]['nu']
    idx=xp.ascontiguousarray(xp.asarray(engine.nearest_index(nu,S.nu_cols),dtype=xp.int32))
    nd=xp.asarray(nu)
    nr=len(nd);ng,nc=idx.shape;ns=len(sh);N=ng*ns
    reduced=[]
    for j,(blur,ratio) in enumerate(S.variants):
        rows=xp.asarray(lib.rows(i,S.T_K,S.V_mod,blur,ratio))
        T=engine._theory_tensor(xp,rows,lib.w0,lib.dw,nd,b,sh,Q)
        U,D,B,C=xp.split(mat@T.T,4)
        g=W@(T*T).T-B*B-C*C
        full=1-xp.maximum(U,0.)**2
        rest=w-xp.maximum(D,0.)**2/xp.maximum(g,1e-16)
        full,rest=[xp.ascontiguousarray(a.reshape(nc,ns,nr).transpose(0,2,1)) for a in (full,rest)]
        f=xp.zeros((8,N),dtype=xp.float64)
        if xp is np:
            for jx,c in enumerate(kind):
                a=full[jx,idx[:,jx]].ravel()
                h=rest[jx,idx[:,jx]].ravel()
                for s in range(8):f[s]+=(a if c==0 or (s>>(c-1))&1 else h)/nc
        else:
            kernel()(((N+127)//128,),(128,),(full,rest,idx,kind,
                        np.int32(nc),np.int32(nr),np.int32(ns),np.int32(N),f))
        pos=f.argmin(1)
        reduced.append(xp.stack([f[xp.arange(8),pos],pos.astype(float)]))
    R=xp.stack(reduced)
    if xp is not np:
        event=xp.cuda.Event(block=True)
        event.record();event.synchronize()
        R=R.get()
    best=R[:,0,:].argmin(0)
    loss,tag=R[best,:,np.arange(8)].T
    return loss,np.stack((best,tag//ns,tag%ns),axis=1).astype(int)

def literal(lib,i,S,X,remain,kind):
    nu=lib.items[i]['nu'];result=np.full(8,np.inf)
    keep=np.broadcast_to(np.ones_like(remain),(8,*remain.shape)).copy()
    for s in range(8):
        for k in range(3):
            if not (s>>k)&1:keep[s,kind==k+1]=remain[kind==k+1]
    def norm(m,T):
        A=np.column_stack([np.ones(m.sum()),S.bias[m]])
        Z=T[m]
        return Z-A@np.linalg.lstsq(A,Z,rcond=None)[0]
    den=(norm(np.ones(len(S.bias),dtype=bool),X)**2).sum(0)
    # Independent brute force positive-amplitude LS. Vectorize over distinct
    # template rows, then gather them without the GPU mapping kernel.
    col=np.arange(len(kind))
    idx=engine.nearest_index(nu,S.nu_cols)
    for blur,ratio in S.variants:
        spectra=lib.rows(i,S.T_K,S.V_mod,blur,ratio)
        for zero,slope in S.shifts:
            T=np.array([np.interp(S.bias-zero-slope*v,lib.w,z) for v,z in zip(nu,spectra)]).T
            for ss,masks in enumerate(keep):
                scores=np.zeros((len(kind),len(nu)))
                for c,m in enumerate(masks):
                    A=norm(m,np.column_stack([X[:,c],T]))
                    y,h=A[:,:1],A[:,1:]
                    t=np.maximum((y*h).sum(0),0)/np.maximum((h*h).sum(0),1e-50)
                    scores[c]=np.sum((y-h*t)**2,axis=0)/den[c]
                result[ss]=min(result[ss],scores[col,idx].mean(1).min())
    return result

def pilot(a):
    import cupy as cp
    lib=Library();checks=[]
    for k in range(4):
        S,X,region,g,meta=mask(k,'primary',True)
        i=17*k+9
        device=a.ids[k%len(a.ids)]
        with cp.cuda.Device(device):
            z=evaluate(cp,lib,i,S,setup(cp,S,X,region,g))[0]
        n=evaluate(np,lib,i,S,setup(np,S,X,region,g))[0]
        m=literal(lib,i,S,X,region,g)
        err=[float(abs(z-n).max()),float(abs(z-m).max())]
        print(k,meta['counts'],meta['total'],err,flush=True)
        assert max(err)<1.e-8
        checks.append(dict(meta=meta,error=err,device=device,material=lib.names[i]))
    dump(a.out/'checks.json',checks)

def measure(a):
    import cupy as cp
    lib=Library()
    for k in range(4):
        with np.load(a.reference/f'main{k}.npz',allow_pickle=False) as t:
            assert np.array_equal(t['labels'],lib.labels()) and np.array_equal(t['names'],lib.names)
            base=t['train'][:,0,15]
        for c in ARMS:
            dest=a.out/f'{c}{k}.npz'
            if dest.exists():
                with np.load(dest,allow_pickle=False) as u:assert abs(u['loss'][:,-1]-base).max()<5.e-8
                continue
            start=time.monotonic()
            S,X,region,g,m=mask(k,c)
            active=iter(range(len(lib)))
            rows={}
            def worker(device):
                with cp.cuda.Device(device),cp.cuda.Stream(non_blocking=True):
                    args=setup(cp,S,X,region,g)
                    for i in active:
                        rows[i]=evaluate(cp,lib,i,S,args)
            with concurrent.futures.ThreadPoolExecutor(len(a.ids)) as pool:
                list(pool.map(worker,a.ids))
            loss,cfg=[np.stack([rows[i][j] for i in range(len(lib))]) for j in (0,1)]
            err=float(abs(loss[:,-1]-base).max())
            assert err<5e-8,err
            m.update(check=err,elapsed=time.monotonic()-start)
            with dest.with_suffix('.partial').open('wb') as f:
                np.savez_compressed(f,loss=loss,cfg=cfg,labels=lib.labels(),meta=json.dumps(m))
            dest.with_suffix('.partial').replace(dest)
            print(k,c,m['counts'],err,round(m['elapsed'],2),flush=True)
    summarize(a.out,False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=Path('allocation'))
    p.add_argument('--pilot',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    a.ids=list(map(int,a.devices.split(',')))
    (pilot if a.pilot else measure)(a)
