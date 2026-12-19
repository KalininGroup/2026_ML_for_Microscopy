from locations import *
from regions import plan
import time,datetime
def execute(start,name,request,net,m):
    def get(p,i):return request(p,i+1,name)
    r=run(start,get,net,m,'plain',policy,cap=23)
    r['total']=r['requests']+2
    assert r['total']<=25
    return r
def block(idx,site):
    lockcheck()
    start_time=time.time()
    t=Field(idx,site)
    net,m=loadmodel()
    stem=D/'records'/(t.name+'_'+str(site))
    with stem.with_suffix('.meta').open('x')as f:json.dump(t.meta,f)
    with gzip.open(stem.with_suffix('.csv.gz'),'xt',newline='')as f,stem.with_suffix('.jsonl').open('x')as out:
        w=csv.writer(f);w.writerow(['j','i','z','x','y','mode','key','seed','wd','sha']+['f'+str(i)for i in range(19)])
        for j,s in enumerate(starts(site)):
            cache={};data={};t.j=j
            def request(p,i,key,mode='narrow'):
                k=p,i,mode
                if k not in cache:cache[k]=t.request(p,i,mode)
                a,wd,seed=cache[k]
                if (k,key)not in data:
                    z=one(np.ascontiguousarray(patch(a,key)))
                    assert np.isfinite(z).all()
                    data[k,key]=z
                    w.writerow([j,i,*p,mode,key,seed,wd,hashlib.sha256(a.tobytes()).hexdigest(),*z])
                return data[k,key]
            request(s,0,'full','wide')
            request(s,1,'full')
            a=cache[s,1,'narrow'][0]
            choices,flags=plan(a,j,idx,site)
            np.save(str(stem)+f'_{j}.npy',a,allow_pickle=False)
            out.write(json.dumps(dict(j=j,start=s,choices=choices,flags=flags))+'\n')
            out.flush()
            for name in sorted(set(choices.values())):
                r=execute(s,name,request,net,m)
                request(tuple(r['end']),r['total']-1,'full','wide')
                out.write(json.dumps(dict(j=j,window=name,**r))+'\n')
            out.flush()
    return stem.name,round(time.time()-start_time,1)
if __name__=='__main__':
    lockcheck()
    (D/'records').mkdir(exist_ok=False)
    with ProcessPoolExecutor(4)as pool:
        jobs=[pool.submit(block,i,j) for i,j in sites()]
        for job in as_completed(jobs):print(job.result(),flush=True)

