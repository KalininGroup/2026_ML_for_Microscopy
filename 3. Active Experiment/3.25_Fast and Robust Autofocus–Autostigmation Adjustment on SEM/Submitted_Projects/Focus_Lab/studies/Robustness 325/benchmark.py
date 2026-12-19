from study import *
from baselines.methods import METHODS
from baselines import episode
import cv2,functools
cv2.setNumThreads(1)
class Recorder(episode.Episode):
    def __init__(self,t,s,cap):
        self.trace=[];self.tried=None
        super().__init__(t,s,cap,accounting='steps')
    def acquire(self,pos):
        before=self.calls
        r=super().acquire(pos)
        if self.calls!=before:self.trace.append(tuple(int(a)for a in r))
        return r
def evaluate(t,v,s,name,config,idx=0,cap=25,fn=None):
    h=t['grid_shape'][0]//2
    ep=Recorder(t,tuple(x+h for x in s),cap)
    rng=np.random.default_rng([15003,int(v[-2:]),idx])
    try:
        final,outcome=ep.finish((fn or METHODS[name]['fn'])(ep,config,rng))
    except episode.OutOfFrames:
        final,outcome=ep.pos,episode.TRUNCATED
    except episode.LeftArea as ex:
        final,outcome=ex.pos,episode.LEFT_AREA
    assert len(ep.trace)==ep.cost and ep.cost<=cap
    ok=int(outcome==episode.SUCCESS)
    # final-read sensitivity. Exit attempts charged. Final confirmation costs one even for a return to a seen pose.
    pending=outcome in (episode.SUCCESS,episode.WRONG_STOP) and tuple(final)!=ep.trace[-1]
    paid=ep.cost+int(pending or outcome==episode.LEFT_AREA)
    ext=any(not ep.inside(x) for x in ep.trace)
    return dict(v=v,name=name,z=s[0],x=s[1],y=s[2],native=ok,requests=ep.cost,outcome=outcome,needs=int(pending),charged=min(cap,paid),exact=int(ok and paid<=cap),strict=int(ok and not ext and paid<=cap),answer=','.join(str(q-h)for q in final))
def control(v):
    h,t=table(v)
    starts=cases(v)
    ref=json.loads((N/'standard/chosen.json').read_text())[v]
    scores=json.loads((N/'standard/tuning.json').read_text())
    fold=next(f for f in FOLDS if v in f['val'])
    assert v not in fold['train']
    config={}
    for name in ('coordinate_sweep','quadratic_line_search','hill_climb'):
        key=name+'25';a=np.mean([scores[w][key]for w in fold['train']],axis=0)
        ix=int(np.lexsort((np.arange(len(a)),a[:,1],-a[:,0]))[0]);assert ix==ref[key]
        config[name]=METHODS[name]['grid'][ix]
    orig=json.loads((N/'standard/results.json').read_text())[v]
    out=[]
    for name,p in config.items():
        rows=[evaluate(t,v,s,name,p,j)for j,s in enumerate(starts)]
        assert abs(np.mean([r['native']for r in rows])-orig[name+'25']['success'])<1e-8
        out.extend(rows)
    out.extend(evaluate(t,v,s,'stop_at_start',{},j)for j,s in enumerate(starts))
    with gzip.open(D/'classical'/(v+'.csv.gz'),'xt',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    return v
class Dynamic:
    def __init__(self,fun):self.fun=fun
    def __getitem__(self,pos):return self.fun(pos)
def light(v):
    h,t=table(v);out=[]
    from baselines.tables import ong_counts
    syn=raw(v)
    @functools.lru_cache(None)
    def get(pos):return ong_counts(cv2.medianBlur(syn.frame(tuple(i-h-2 for i in pos))[0],3))
    for k in ('P','R12','R34','S12','S34'):t['ong3__'+k]=Dynamic(lambda p,k=k:get(p)[k])
    for name in ('random_sampling','nelder_mead','ong1997'):
        grid=METHODS[name]['grid']
        # All six simplex settings; fixed subsample of the much larger parameter grids.
        ix=np.random.default_rng(814).choice(len(grid),min(8,len(grid)),replace=False)
        for k in sorted(ix):
            for j,s in enumerate(sample(v)):
                r=evaluate(t,v,s,name,grid[k],j)
                out.append(dict(config=k,**r))
    save('light/'+v+'.csv',out)
    return v
def heavy(v):
    h,t=table(v);out=[]
    for name in ('gpr_exploit','beacon'):
        grid=METHODS[name]['grid'];ix=0 if name=='gpr_exploit' else next(j for j,p in enumerate(grid)if p['r']==2 and p['iterations']==15 and p['noise_level']==.01)
        for j,s in enumerate(sample(v)):
            r=evaluate(t,v,s,name,grid[ix],j)
            out.append(dict(config=ix,**r))
    save('heavy/'+v+'.csv',out)
    return v
if __name__=='__main__':
    lock()
    for folder,fn in [('classical',control),('light',light),('heavy',heavy)]:
        if len(sys.argv)>1 and folder not in sys.argv:continue
        (D/folder).mkdir()
        with ProcessPoolExecutor(4)as pool:
            for v in pool.map(fn,VOLS):print(folder,v,flush=True)

