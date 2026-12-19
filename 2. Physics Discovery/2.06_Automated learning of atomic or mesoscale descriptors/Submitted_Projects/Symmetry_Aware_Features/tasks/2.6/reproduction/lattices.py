"""Equivalent fast path for released Kawasaki MC, and explicitly separate diagonal extension."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import sys
import numpy as np
from numba import njit
from notebooks import ROOT, spatial

GRID = np.linspace(0, 1.2, 17)
SHIFT = (4,7,10,14)
SPLITS = {'fit': (63010,8), 'review': (63410,4), 'replay': (63910,8)}

@njit(cache=True)
def evolve(spins, w, diagonal, rng, sweeps, burn, stride):
    n = len(spins)
    samples = np.empty(((sweeps-1-burn)//stride+1,n,n),np.int8)
    for t in range(sweeps):
        for _ in range(n*n):
            a,b = rng.integers(0,n),rng.integers(0,n)
            c,d = rng.integers(0,n),rng.integers(0,n)
            u,v = spins[a,b],spins[c,d]
            if u==v: continue
            # Exclude mutual bonds. Swapping two unlike sites leaves their common bond unchanged.
            de=0.
            for k in range(8 if diagonal else 4):
                dy=(-1,1,0,0,-1,-1,1,1)[k]
                dx=(0,0,-1,1,-1,1,-1,1)[k]
                aa,bb=(a+dy)%n,(b+dx)%n
                cc,dd=(c+dy)%n,(d+dx)%n
                weight=w if k<4 else diagonal
                if (aa,bb)!=(c,d):
                    de+=weight*((v!=spins[aa,bb])-(u!=spins[aa,bb]))
                if (cc,dd)!=(a,b):
                    de+=weight*((u!=spins[cc,dd])-(v!=spins[cc,dd]))
            # Mirror notebook arithmetic at multiples of w, avoiding roundoff on zero-cost swaps.
            # The exact NN path below uses the organizer's original order of operations.
            if de<=1e-12 or rng.random()<=np.exp(-de):
                spins[a,b],spins[c,d]=v,u
        if t>=burn and (t-burn)%stride==0: samples[(t-burn)//stride]=spins
    return spins,samples

@njit(cache=True)
def nnenergy(s,r,c,w):
    n=len(s); v=s[r,c]
    return w*(int(v!=s[(r-1)%n,c])+int(v!=s[(r+1)%n,c])+int(v!=s[r,(c-1)%n])+int(v!=s[r,(c+1)%n]))

@njit(cache=True)
def official_nn(s,w,rng,sweeps,burn,stride):
    n=len(s)
    samples=np.empty(((sweeps-1-burn)//stride+1,n,n),np.int8)
    for t in range(sweeps):
        for _ in range(n*n):
            a,b,c,d=rng.integers(0,n),rng.integers(0,n),rng.integers(0,n),rng.integers(0,n)
            if s[a,b]==s[c,d]: continue
            before=nnenergy(s,a,b,w)+nnenergy(s,c,d,w)
            s[a,b],s[c,d]=s[c,d],s[a,b]
            de=nnenergy(s,a,b,w)+nnenergy(s,c,d,w)-before
            if de>0 and rng.random()>np.exp(-de): s[a,b],s[c,d]=s[c,d],s[a,b]
        if t>=burn and (t-burn)%stride==0: samples[(t-burn)//stride]=s
    return s,samples

def render(s,rng):
    # Separable Gaussian sum, with the notebook's pixel coordinates, noise, and draw order.
    n=len(s); p=8; h=p*n
    pos=np.arange(h)[:,None]-(np.arange(n)*p+p/2)[None,:]
    g=np.exp(-pos**2/(2*1.25**2))
    img=g@(np.where(s,1.25,.70)*rng.normal(1.,.04,s.shape))@g.T
    yy,xx=np.ogrid[:h,:h]
    img+=.12*(np.sin(2*np.pi*xx/h*1.1)+.7*np.cos(2*np.pi*yy/h*.8))
    img+=rng.normal(0,.12,img.shape)
    img-=img.min()
    return img/img.max()

def equivalence():
    src=spatial()
    for seed,w in [(42,0.),(74,.525),(571,1.2)]:
        rng=np.random.default_rng(seed)
        ref,frames=src['kawasaki_mc'](12,.45,w,32,8,7,np.random.default_rng(seed))
        fast,stack=official_nn(src['make_random_lattice'](12,.45,rng),w,rng,32,8,7)
        assert np.array_equal(ref,fast) and np.array_equal(frames,stack)
        img,_=src['render_stm'](ref,rng=np.random.default_rng(seed))
        np.testing.assert_allclose(img,render(ref,np.random.default_rng(seed)),atol=2e-14)
    print('3 final lattices, 12 saved snapshots and 3 STM renders matched the original functions.',flush=True)

def group(job):
    split,gid=job
    src=spatial()
    path=ROOT/'data'/f'{split}-{gid}.npz'
    if path.exists(): return
    spins=[]; images=[]; codes=[]; signs=[]
    for sign in ([0] if split=='fit' else [0,-1,1]):
        for k in (range(17) if sign==0 else SHIFT):
            rng=np.random.default_rng([gid,k,sign+1,726])
            s=src['make_random_lattice'](24,.45,rng)
            w=GRID[k]
            if sign:
                final,_=evolve(s,w,sign*.3*w,rng,260,100,40)
            else:
                final,_=official_nn(s,w,rng,260,100,40)
            spins.append(final); images.append(render(final,rng).astype('float32'))
            codes.append(k); signs.append(sign)
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,spins=spins,images=images,k=codes,sign=signs)
    tmp.rename(path)

if __name__=='__main__':
    equivalence()
    for split in sys.argv[1:]:
        start,count=SPLITS[split]
        with ProcessPoolExecutor(2) as pool: list(pool.map(group,[(split,g) for g in range(start,start+count)]))
        print(f'{split} generated',flush=True)
