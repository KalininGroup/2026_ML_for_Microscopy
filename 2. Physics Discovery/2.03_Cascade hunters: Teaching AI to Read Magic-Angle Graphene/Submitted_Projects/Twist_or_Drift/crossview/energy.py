"""Exploratory dependence of transfer on selected energy bands."""
from geometry import *
import argparse,concurrent.futures,queue

def analysis(key,limit,drop,device,main):
    import cupy as cp
    h=Field(key)
    bias,h.gate,x,nu=select(h.B,e_hi=float(limit))
    assert np.array_equal(nu,h.nu)
    axis=np.floor((np.abs(bias)+1.e-8)/10).astype(int).clip(0,5)
    good=axis!=drop
    h.bias=bias[good]
    h.X=x[good]
    h.S=make_search(h.B,h.bias,h.gate)
    assert len(h.bias)>8
    T=h.transform(h.X[None])
    Q=h.S.Q;Z=h.X-Q@(Q.T@h.X)
    weight=(Z*Z).sum(0)
    W=h.masks()
    pred=within(h,T,W)
    src={'partner':h.A,'AB':load_panel('wong2020','fig3a')}
    if limit<=35:
        k=KEYS[1-KEYS.index(key)]
        src['other']=load_panel(k,PAIRS[k][0])
    configs={}
    with cp.cuda.Device(device):
        pool=cp.get_default_memory_pool();pool.set_limit(size=1050*2**20)
        pool.free_all_blocks()
        for tag,p in src.items():
            A=Alignment(h,p)
            Y,I,codes,err=A.fit(p['didv'][None],T,W,cp)
            pred[tag]=Y;pred[tag+'_identity']=I
            configs[tag]=[A.decode(t) for t in codes[0]]
        pool.free_all_blocks()
    pred['fusion']=unit(pred['partner']+pred['interpolation'])
    vals={}
    for k,Y in pred.items():
        v=loss(Y,T)[0]
        if drop==-1 and limit==(35 if key==KEYS[0] else 10):
            assert abs(float(v.mean())-main[key]['real']['10']['methods'][k]['mean'])<1.e-10
        scalar=np.maximum(0,(Y*T).sum(2,keepdims=True))
        err=(T-Y*scalar)**2
        np.testing.assert_allclose(err[0].sum(1),v,atol=2.e-12)
        avg=lambda z:dict(equal=float(z.mean()),energy=float(np.average(z,weights=weight)))
        cells=[avg(err[0][:,axis[good]==j].sum(1)) for j in range(6)]
        vals[k]=dict(**avg(v),components=cells)
        for mode in ('equal','energy'):
            assert abs(sum(vv[mode] for vv in cells)-vals[k][mode])<1.e-10
    return dict(limit=int(limit),excluded=None if drop==-1 else int(drop),n_bias=len(h.bias),loss=vals,settings=configs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    base=json.loads((a.root/'real_only.json').read_text())
    out={k:{} for k in KEYS}
    tasks=queue.Queue()
    for k in KEYS:
        for i in range(5,61 if k==KEYS[0] else 11,5):tasks.put((k,i,-1))
    for j in range(6):tasks.put((KEYS[0],60,j))
    def loop(dev):
        while True:
            try:k,i,j=tasks.get_nowait()
            except queue.Empty:break
            r=analysis(k,i,j,dev,base)
            tag='range_%02d'%i if j==-1 else 'omit_%d'%j
            out[k][tag]=r
            print(dev,k,tag,'ok',flush=True)
    devices=list(map(int,a.devices.split(',')))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(loop,devices))
    assert [len(out[k]) for k in KEYS]==[18,2]
    save(a.root/'energy.json',out)

if __name__=='__main__':main()
