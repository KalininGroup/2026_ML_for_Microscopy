from modes import *
from signals import read,VOLS,DATES
from concurrent.futures import ProcessPoolExecutor
from episodes import cases
from replay import Exit
def consistency():
    a=(P/'code/focus_first.py').read_text()
    b=(D/'consensus_stop.py').read_text()
    assert a.replace('and peak[0]>last[0]and cost(', 'and peak[0]>last[0] and peak[17]>last[17] and cost(')==b and b!=a
    assert len(set(starts()))==16
    net,m=loadmodel()
    for start in starts():
        def request(mag,p,i,digital=False):return np.random.default_rng(998+i).normal(size=19)
        d={n:execute(start,n,request,net,m)for n in names}
        assert d['sham']['path']==d['switch']['path']==d['digital']['path']
        assert d['high']['path']==d['low']['path'] and d['low']['path'].startswith(d['low_veto']['path'])
    print('One-line intervention, signed starts and control accounting verified')
def existing(v):
    import pandas as pd
    a=read(v);mid=len(a)//2
    from basis import C
    # Saved trace prefixes suffice. Labels used only for evaluation. All exits counted as before.
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        rows=[r for r in csv.DictReader(f)if r['rule']=='agreement' and r['split']=='date' and r['cap']=='25']
    import sys
    from learn import load
    mat=np.array(json.loads((P/'code/align.json').read_text())['date'][v])
    models={k:load(v,'date','full',k)for k in (325,326,327)}
    result=[]
    for r in rows:
        k=int(r['seed']);start=tuple(int(r[c])for c in 'zxy')
        old=int(r['outcome']=='success')
        n=int(r['requests'])
        if int(r['override'])==0:
            result.append([old,old,0,n,n]);continue
        def get(pos,i):return a[tuple(t+mid for t in pos)]
        q=run(start,get,models[k],mat,'agreement',conservative)
        assert r['path'].startswith(q['path'])
        result.append([old,q['exact'],int(r['path']!=q['path']),n,q['requests']])
    assert len(result)==3*len(cases(v))
    nums=np.array(result)
    return dict(v=v,date=DATES[v],total=len(nums),salvaged=int(sum(nums[:,1]>nums[:,0])),lost=int(sum(nums[:,1]<nums[:,0])),
                original=nums[:,0].mean(),veto=nums[:,1].mean(),changed=int(nums[:,2].sum()),saved=(nums[:,3]-nums[:,4]).mean())
if __name__=='__main__':
    consistency()
    if 'replay'in sys.argv:
        lockcheck()
        with ProcessPoolExecutor(3)as pool:res=list(pool.map(existing,VOLS))
        save('hitachi.csv',res)
        print({k:np.mean([r[k]for r in res])if k in ['original','veto','saved']else sum(r[k]for r in res)for k in ['original','veto','saved','lost','salvaged','changed','total']})

