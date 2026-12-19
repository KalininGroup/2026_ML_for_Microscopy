"""The nonlearned candidate trajectories are independent of any training set.
Each fold ranks candidates using only other dates. It replays the chosen one on the held date.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from layout import *
from fractions import Fraction
from statistics import mean
OUT=home/'results'
GRID=list(product(('raw','half','blur','multi'),((1,),(2,1),(3,1))))
def smooth(pic):
    return float(np.logaddexp(*image_features(cv2.GaussianBlur(pic.astype(np.float32),(5,5),0))[:2]))
def scores(v):
    f=read(v)
    g=GridImages(Path(os.environ['SEM_DATA']),v,cache_size=2)
    d={s:{}for s,_ in GRID}
    with np.load(features(v),allow_pickle=False)as data:
        for c,key in zip(data['xyz'],data['keys']):
            q=vec(c);x=f[q];pic=g.image(q)
            assert hashed(pic)==key.decode()
            d['raw'][q]=float(np.exp(x[0])+np.exp(x[1]))
            d['half'][q]=float(np.logaddexp(x[4],x[5]))
            d['blur'][q]=smooth(pic)
            d['multi'][q]=float(np.logaddexp(x[0::4],x[1::4]).mean())
    return d
def sweep(v):
    d=scores(v);runs=[]
    for kind in ('translated','wall'):
        setups=list(layouts(half(v),kind))
        for mode,fn in [('strict',fast),('known',bounded)]:
            for index,(s,steps) in enumerate(GRID):
                exact=cost=n=0
                for c,qs,ref,w in setups:
                    for q in qs:
                        r=call(Recorded(q,w,d[s],None),fn,'search',steps)
                        assert r[-1]!=3
                        exact+=int(r[:3]==Z and r[-1]!=2)
                        cost+=r[3];n+=1
                runs.append(dict(volume=v,day=date[v],kind=kind,mode=mode,config=index,score=s,steps=str(steps),n=n,hits=exact,cost=cost))
    print(v,'candidate rates calculated',flush=True)
    return runs
def select(rr):
    sel=[]
    for d,kind,mode in product(days,('translated','wall'),('strict','known')):
        rank=[]
        for i in range(len(GRID)):
            eligible=[r for r in rr if r['day']!=d and r['kind']==kind and r['mode']==mode and int(r['config'])==i]
            assert sorted(r['volume']for r in eligible)==[v for v in vols if date[v]!=d]
            def avg(key):
                return mean(mean(Fraction(int(r[key]),int(r['n']))for r in eligible if r['day']==t)for t in days if t!=d)
            rank.append((-avg('hits'),avg('cost'),i))
        neg,cost,i=min(rank)
        sel.append(dict(test_date=d,kind=kind,mode=mode,config=i,score=GRID[i][0],steps=str(GRID[i][1]),
                        training_rate=100*float(-neg),training_cost=float(cost)))
    return sel
def prepare():
    OUT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=6)as pool:rr=sum(pool.map(sweep,vols),[])
    table(OUT/'candidates.csv',rr)
    table(OUT/'selected.csv',select(rr))
def chosen(date_,kind):
    return {r['mode']:GRID[int(r['config'])]for r in rows(OUT/'selected.csv') if r['test_date']==date_ and r['kind']==kind}

