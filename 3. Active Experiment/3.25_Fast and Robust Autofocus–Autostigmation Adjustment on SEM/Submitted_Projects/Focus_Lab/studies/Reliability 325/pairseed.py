"""Post-review sensitivity only. Same fields, charge every request; align the noise by movement number.
Reuse original measured frames when possible. A repeat gets a separate fresh seed."""
from sim325 import *
def aligned(original):
    count=0;last=None
    def get(p,i,g):
        nonlocal count,last
        if not g:return original(p,i,0)
        if p==last:return original(p,70,1)
        count+=1;last=p
        return original(p,count,g)
    return get
def align_block(path):
    with gzip.open(path,'rt')as f:before=[json.loads(line)for line in f]
    meta=before[0]['meta'];idx=meta['idx'];site=meta['site']
    t=Field(idx,site);assert t.meta==meta
    net,m=loadmodel()
    with gzip.open(R/'matched'/path.name,'xt')as out:
        for a in before:
            j=a['j'];s=starts(site+100)[j]
            mem={tuple(r['key']):r for r in a['frames']};new=[]
            def baseget(p,i,g):
                k=(*p,i,g)
                if k not in mem:
                    twin=t.t;twin.st.mag=500000 if g else 250000;twin.st.contrast=50-t.interval*g
                    z,x,y=p
                    assert 0<t.wd+z*3e-6<.05 and max(abs(t.sx+6*x),abs(t.sy+6*y))<=100
                    seed=64100000+idx*100000+site*10000+j*100+i
                    im,info=frame(twin,t.wd+3e-6*z,t.sx+6*x,t.sy+6*y,seed)
                    assert info['stub']==t.name
                    mem[k]=dict(key=k,seed=seed,hash=hashlib.sha256(im.tobytes()).hexdigest(),**extract(im,g))
                    new.append(mem[k])
                return mem[k]
            runs={r['arm']:r for r in a['runs']}
            for name in ('discard','repeat','random'):
                runs[name]=method(s,aligned(baseget),net,m,name,a['timing'])
            # Discard consumes one more image but must now match the no-repeat search move for move.
            def path_only(name):return [tuple(r[0]) for i,r in enumerate(runs[name]['actions']) if i!=runs[name]['repeat'] or i==0]
            assert path_only('discard')==path_only('short')
            assert runs['discard']['images']==runs['short']['images']+1
            out.write(json.dumps(dict(j=j,runs=runs,new=new))+'\n')
    return path.name
def verify():
    import pandas as pd
    net,m=loadmodel();rows=[]
    for f in sorted((R/'matched').glob('*.gz')):
        with gzip.open(R/'sim'/f.name,'rt')as init,gzip.open(f,'rt')as follow:
            for a,b in zip(map(json.loads,init),map(json.loads,follow),strict=True):
                j=a['j'];assert b['j']==j
                meta=a['meta'];idx=meta['idx'];site=meta['site']
                bank={tuple(r['key']):r for r in a['frames']+b['new']}
                def baseget(p,i,g):
                    r=bank[(*p,i,g)]
                    assert r['seed']==64100000+idx*100000+site*10000+j*100+i
                    return r
                for name in ('discard','short','repeat','random','full'):
                    q=method(starts(site+100)[j],aligned(baseget),net,m,name,a['timing'])
                    assert json.loads(json.dumps(q))==b['runs'][name]
                    assert q['images']<=25 and int(not any(q['end']))==q['exact']
                    rows.append(dict(field=meta['field'],site=site,start=j,arm=name,exact=q['exact'],images=q['images'],travel=q['travel'],visited=q['visited']))
    df=pd.DataFrame(rows);assert len(df)==600
    df.to_csv(R/'paired_seed.csv',index=False)
    summary=df.groupby([np.where(df.field=='paper','paper','other'),'arm']).agg(exact=('exact','sum'),images=('images','mean'),travel=('travel','mean'),visited=('visited','sum'))
    summary.to_csv(R/'paired_summary.csv')
    print(summary)
if __name__=='__main__':
    checks()
    if 'check' not in sys.argv:
        (R/'matched').mkdir()
        with ProcessPoolExecutor(5)as pool:
            for v in pool.map(align_block,sorted((R/'sim').glob('*.gz'))):print(v,flush=True)
    verify()

