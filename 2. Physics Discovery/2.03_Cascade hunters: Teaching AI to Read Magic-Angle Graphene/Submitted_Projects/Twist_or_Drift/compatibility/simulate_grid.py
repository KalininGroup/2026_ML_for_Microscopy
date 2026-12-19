"""One real panel, one template and two ensembles per independent job."""
from simulate import geometry,Renderer,draw,save,digest,Path,np,time,Library,BATCH,SEED,N,HERE,json
from statistic import project,statistic
from concurrent.futures import ThreadPoolExecutor
import argparse,sys,queue,os
sys.path.insert(0,str(HERE.parent/'extension'))
from analyze_real import select_panel,load_panel,PANELS,fingerprint
from worlds import __file__ as worlds_file
from profile_gate import __file__ as kernel_file


def codes():
    files=[HERE/s for s in ('spectra.cu','simulate.py','statistic.py','RANK.md')]+[Path(worlds_file),Path(kernel_file)]
    return fingerprint(*(p.read_bytes() for p in files))


def inputs(lib,cache,devices):
    G={f:geometry(f) for f in range(4)}
    meta={}
    for f,g in G.items():
        tab=select_panel(lib,g.panel,cache,devices,'64')
        meta[f]=dict(names=lib.names,panel=g.panel['key'],signature=tab['signature'],
                     losses=[tab['fits'][name][0]['train'] for name in lib.names])
    return G,meta


def execute(lib,renderer,k,tag,path,truth,device,measure=False):
    import cupy as cp
    g=renderer.g
    t=time.perf_counter()
    draw_n=BATCH*2 if measure else N
    seed=SEED-1 if measure else SEED
    assert draw_n%BATCH==0
    source=lib.items[k]
    fp=fingerprint(source['nu'],source['Af'],source['Ac'],lib.w,g.axis,g.gate,
                   tag.encode(),truth['signature'].encode())
    metadata=dict(fov=g.f,template=lib.names[k],name=g.panel['key'],k=k,seed=seed,
                  batch=BATCH,size=draw_n,code=tag,inputs=fp,observed=truth['losses'][k])
    if path.exists():
        data=json.loads(path.read_text())
        assert all(data[key]==v for key,v in metadata.items())
        assert len(data['M'])==len(data['S'])==draw_n
        return False
    c=lib.cascade(k)
    dim=(len(g.gate),len(g.bias))
    Q=cp.asarray(g.search.Q)
    A=cp.empty((draw_n*2+1,*dim),dtype=cp.float32)
    A[0]=project(cp.asarray(np.ascontiguousarray(g.real.T)),Q)
    auxiliary=[]
    for block in range(draw_n//BATCH):
        priors,z=draw(g,k,block,count=BATCH,seed=seed)
        maps,_,info=renderer.simulate(c,priors,z)
        start=1+2*BATCH*block
        A[start:start+2*BATCH]=project(maps.reshape(-1,*dim),Q)
        auxiliary.append(info)
        del z,maps
    scores=cp.asnumpy(statistic(lib,k,g.search,A))
    assert np.isfinite(scores).all() and scores.max()<=1.00001
    diff=abs(float(scores[0])-metadata['observed'])
    assert diff<1.e-5,(metadata,diff)
    M,S=scores[1:].reshape(-1,2,BATCH).transpose(1,0,2).reshape(2,draw_n)
    detail={key:np.concatenate([x[key] for x in auxiliary]).tolist() for key in auxiliary[0]}
    peak=cp.get_default_memory_pool().total_bytes()/2**20
    dt=time.perf_counter()-t
    save(path,dict(**metadata,**detail,M=M.tolist(),S=S.tolist(),real_diff=diff,
                   elapsed=dt,device=device,pool_mib=peak))
    print('finished',g.f,k,device,round(dt,2),'s',round(peak,1),'MiB','delta',format(diff,'.3g'),flush=True)
    return True


def card(worker,q,G,meta,lib,tag,a):
    import cupy as cp
    with cp.cuda.Device(worker):
        pool=cp.get_default_memory_pool()
        pool.set_limit(size=a.cap*2**20)
        pool.free_all_blocks()
        render={f:Renderer(g) for f,g in G.items()}
        count=0;last=None
        while not q.empty():
            try:f,k=q.get_nowait()
            except queue.Empty:break
            if last!=f:pool.free_all_blocks()
            path=a.out/('fov%d_%03d.json'%(f,k))
            new=execute(lib,render[f],k,tag,path,meta[f],worker,a.measure)
            count+=int(new)
            if new and pool.total_bytes()>.85*a.cap*2**20:pool.free_all_blocks()
            last=f
        return count


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--cap',type=int,default=1420)
    p.add_argument('--measure',action='store_true')
    a=p.parse_args()
    devices=list(map(int,a.devices.split(',')))
    pilot=json.loads(a.pilot.read_text())
    assert len(pilot)==4 and all(z['max_relative_image_error']<2.e-6 and z['max_loss_error']<1.e-5 for z in pilot)
    a.out.mkdir(exist_ok=True,parents=True)
    tag=codes()
    lib=Library();assert len(lib)==86
    g,meta=inputs(lib,a.cache,devices)
    q=queue.Queue()
    if a.measure:
        for i,k in enumerate([8,30,57,79]):q.put((i,k))
    else:
        for f in (2,1,3,0):
            for k in range(86):q.put((f,k))
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(card,d,q,g,meta,lib,tag,a) for d in devices]
        counts=[v.result() for v in futures]
    assert q.empty()
    print('new on each device',counts,'files',len(list(a.out.glob('fov*.json'))))
    assert len(list(a.out.glob('fov*.json')))==(4 if a.measure else 344)


if __name__=='__main__':main()
