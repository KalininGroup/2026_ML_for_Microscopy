from basis import *
import random,itertools,hashlib,gzip
from concurrent.futures import ProcessPoolExecutor,as_completed
from replay import encode
from calibration import policy as original_policy
from consensus_stop import tune_focus as conservative_policy
from collections import Counter
def conservative(first,buy,net,mat,rule,out,cap):
    conservative_policy(first,buy,cap,'agreement',net,mat,None,Counter())
def starts():
    blocked=set(old_starts())
    g=random.Random(23117);out=[]
    for signs in itertools.product([-1,1],repeat=3):
        q=[tuple(i*j for i,j in zip(signs,mag)) for mag in itertools.product([1,2],repeat=3)]
        out+=g.sample([s for s in q if s not in blocked],2)
    assert len(set(out))==16 and set(out).isdisjoint(blocked)
    return out
def arm(name):
    kind='plain' if name.endswith('_plain') else 'agreement'
    short=name.startswith(('switch','sham','digital'))
    high=name.startswith(('switch','high'))
    return (500000 if high else 250000),short,kind
def execute(start,name,request,net,matrix):
    mag,short,kind=arm(name)
    if short:request(250000,start,0)
    def get(p,i):return request(mag,p,i+int(short),name=='digital')
    m=matrix.copy()
    if name=='low_flip':m[:,1]*=-1
    r=run(start,get,net,m,kind,conservative if name=='low_veto' else original_policy,cap=23 if short else 25)
    end=tuple(r['end'])
    if short:request(250000,end,r['requests']+1)
    r['total']=r['requests']+2*int(short)
    assert r['total']<=25
    return r
names=['low','low_plain','low_flip','low_veto','high','sham','digital','switch','high_plain','switch_plain']
def work(idx):
    lockcheck()
    net,matrix=loadmodel()
    t=setup_scene(idx)
    label=STUBS[idx][0]
    with (D/'records'/(label+'.jsonl')).open('x')as paths,gzip.open(D/'records'/(label+'.csv.gz'),'xt',newline='')as f:
        w=csv.writer(f)
        w.writerow(['j','i','mag','z','x','y','seed','wd_um','hash']+['f'+str(i)for i in range(19)]+['d'+str(i) for i in range(19)])
        for j,start in enumerate(starts()):
            cache={}
            def request(mag,p,i,digital=False):
                k=(mag,p,i)
                if k not in cache:
                    seed=18000000+idx*10000+j*100+i
                    a,meta=scan(t,idx,mag,p,seed)
                    data=one(a)
                    assert np.isfinite(data).all()
                    zoom=one(cv2.resize(a[97:291,97:291],(388,388),interpolation=cv2.INTER_LINEAR)) if mag==250000 else data
                    w.writerow([j,i,mag,*p,seed,meta['true_wd_m']*1e6,hashlib.sha256(a.tobytes()).hexdigest(),*data,*zoom])
                    cache[k]=(data,zoom)
                return cache[k][int(digital)]
            for name in names:
                r=execute(start,name,request,net,matrix)
                paths.write(json.dumps(dict(idx=idx,field=label,name=name,start=start,j=j,**r))+'\n')
            paths.flush()
    return label
if __name__=='__main__':
    lockcheck()
    (D/'records').mkdir(exist_ok=False)
    with ProcessPoolExecutor(4)as pool:
        jobs=[pool.submit(work,i)for i in range(8)]
        for j in as_completed(jobs):print(j.result(),flush=True)

