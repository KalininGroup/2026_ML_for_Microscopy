"""Replay the very same random fields inside the organisers' CPU generator."""
from simulate import np,time,geometry,Library,Renderer,Grid,make_pseudo,render_rows,draw,save,Path,SEED
from statistic import project,statistic
from chreal.engine import fit_maps_multi
import argparse


class Replay:
    def __init__(self,fields,i):
        self.x=fields;self.i=i;self.n=0;self.m=0;self.col=0
    def normal(self,loc=0.,scale=1.,size=None):
        self.n+=1
        if self.n<=3:
            z=self.x[('jitter','local','floor')[self.n-1]][self.i]
            val=z.T
        elif self.n==4:val=self.x['strength'][self.i,self.x['glitch'][self.i]<.02]
        else:
            assert self.n==5
            return np.zeros(size)
        assert np.shape(val)==np.shape(np.empty(size))
        return loc+scale*val
    def uniform(self,size=None):
        self.m+=1
        if self.m<=self.x['phase'].shape[1]:val=self.x['phase'][self.i,self.m-1]
        else:val=self.x['glitch'][self.i]
        assert val.size==size
        return val


def literal(cas,g,q,n,i,arm,clean):
    kw=dict(q[i])
    if arm:
        for key in ('noise_white','noise_floor','noise_pink','col_jitter'):kw[key]*=2.
        cas,kw=render_rows(cas,kw,g.gate)
    replay=Replay(n,i)
    with np.errstate(over='ignore'):
        out=make_pseudo(cas,kw,Grid(g.axis,g.gate),rng=replay,clip_gate=False,noise=not clean,max_nu_gap=1.)
    if not clean:assert replay.n==5 and replay.m==len(g.gate)+1
    return out['didv'][g.start:].T


def check(lib,f,k,device,count):
    import cupy as cp
    t=time.perf_counter()
    g=geometry(f)
    c=lib.cascade(k)
    params,z=draw(g,k,0,count,SEED-1)
    gpu=Renderer(g)
    samples,quiet,info=gpu.simulate(c,params,z,clean=True)
    predicted=statistic(lib,k,g.search,project(samples.reshape(-1,len(g.gate),len(g.bias)),cp.asarray(g.search.Q)))
    scores=cp.asnumpy(predicted)
    areas=[];noisy=[]
    for arm in (0,1):
        for i in range(count):
            for clean,got in [(False,samples),(True,quiet)]:
                ref=literal(c,g,params,z,i,arm,clean)
                if not clean:noisy.append(ref.T)
                rel=np.linalg.norm(ref-cp.asnumpy(got[arm,i]))/np.linalg.norm(ref)
                areas.append(float(rel))
    assert max(areas)<2.e-6,areas
    # CPU64 at one observation per arm. Full double search over all columns.
    test=[0,count]
    ref=fit_maps_multi(lib,g.search,np.asarray(noisy)[test],np.ones((1,len(g.gate))),
                       devices=None,dtype=np.float64,items=[k],topk=1)
    diff=np.max(abs(scores[test]-ref['tk_tot'][0,0,:,0]))
    assert diff<1.e-5,diff
    assert np.isfinite(scores).all()
    result=dict(panel=g.panel['key'],template=lib.names[k],device=device,batches=count,
                max_relative_image_error=max(areas),max_loss_error=float(diff),seconds=time.perf_counter()-t,
                n_glitched=int((z['glitch']<.02).sum()),peak_mib=cp.get_default_memory_pool().total_bytes()/2**20)
    print(result,flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    import cupy as cp
    lib=Library();rows=[]
    for f,device in enumerate(map(int,a.devices.split(','))):
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().set_limit(size=1450*2**20)
            rows.append(check(lib,f,[6,24,52,79][f],device,a.count))
            cp.get_default_memory_pool().free_all_blocks()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    save(a.out,rows)
