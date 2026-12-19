from modes import *
from concurrent.futures import ProcessPoolExecutor,as_completed
def job(idx):
    t=setup_scene(idx)
    net,m=loadmodel()
    name=STUBS[idx][0]
    bc=(getattr(t.st,'cal',None)or {}).get('brightness_contrast')or {}
    delta=float(bc.get('contrast_doubling_pct',10.))
    assert t.st.contrast==50 and t.st.brightness==50
    t.st.contrast-=delta
    rows=[]
    with gzip.open(D/'gain'/f'{name}.csv.gz','xt',newline='')as f:
        w=csv.writer(f)
        w.writerow(['j','i','z','x','y','seed','hash']+['f'+str(i) for i in range(19)])
        for j,start in enumerate(starts()):
            def request(mag,p,i,digital=False):
                assert mag==250000 and not digital
                seed=18000000+idx*10000+j*100+i
                a,info=scan(t,idx,mag,p,seed)
                rng=np.random.default_rng(seed);ne=info['electrons_per_pixel']
                x=(rng.poisson(info['_clean']).astype(np.float32) if ne<5e4 else info['_clean'])/ne
                g=.3/imaging.reference_level('AsB' if t.st.detector=='aBSD' else t.st.detector,t.st.volts*1e-3)
                y=x*g+rng.normal(0,.01,x.shape).astype('float32')
                assert np.array_equal(a,(np.clip(.5+(y-.4)*.5*1.2,0,1)*255+.5).astype('uint8'))
                ft=one(a)
                w.writerow([j,i,*p,seed,hashlib.sha256(a.tobytes()).hexdigest(),*ft])
                return ft
            r=execute(start,'low',request,net,m)
            rows.append(dict(field=name,j=j,contrast=t.st.contrast,start=start,**r))
    with (D/'gain'/f'{name}.json').open('x')as f:json.dump(rows,f)
    return name
def recount():
    import pandas as pd
    net,m=loadmodel();rows=[]
    for path in sorted((D/'gain').glob('*.json')):
        with gzip.open(path.with_suffix('.csv.gz'),'rt')as f:
            bank={tuple(int(a[k])for k in ('j','i','z','x','y')):np.array([float(a['f'+str(i)])for i in range(19)])for a in csv.DictReader(f)}
        u=set()
        for r in json.loads(path.read_text()):
            j=r['j'];s=starts()[j];assert list(s)==r['start']
            def request(mag,p,i,digital=False):
                k=(j,i,*p);u.add(k)
                return bank[k]
            result=execute(s,'low',request,net,m)
            for k in ['path','exact','travel','total','err']:assert result[k]==r[k]
            seq=np.cumsum([s]+decode(r['path']),axis=0)
            assert int(not seq[-1].any())==r['exact'] and len(seq)==r['total']
            rows.append(dict(field=r['field'],j=j,exact=r['exact'],visited=int((seq==0).all(1).any()),travel=r['travel'],total=r['total'],err=r['err']))
        assert u==set(bank)
    f=pd.DataFrame(rows);assert len(f)==128
    f.to_csv(D/'gain_verified.csv',index=False)
    print(f.groupby('field').mean().round(4).to_string())
    print(f.mean(numeric_only=True))
if __name__=='__main__':
    lockcheck()
    if sys.argv[1]=='run':
        (D/'gain').mkdir(exist_ok=False)
        with ProcessPoolExecutor(2)as pool:
            jobs=[pool.submit(job,i)for i in range(8)]
            for j in as_completed(jobs):print(j.result(),flush=True)
    recount()

