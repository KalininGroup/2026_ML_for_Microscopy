from study import *
from paths325 import motion
import pandas as pd
def streams(v):
    with gzip.open(L/'paths'/f'{v}.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            if r['cap']=='25':yield r
    with gzip.open(V/'budgets'/f'{v}.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            if r['cap']!='20':continue
            for col in ('exact','exit','forced','strict'):r[col]=int(r[col]=='True')
            r['first']=max(0,int(r['first']))
            r['arm']=r['rule']
            yield r
def part(v):
    a=read(v);h=len(a)//2
    with gzip.open(D/'stops'/f'{v}.csv.gz','xt',newline='',compresslevel=2)as of:
        writer=csv.writer(of)
        writer.writerow('v date split seed cap arm z x y exact strict seen pass_by timeout oracle_cost requests travel exit six_at six_ok six_strict bracket_at bracket_ok bracket_strict start_radius'.split())
        for r in streams(v):
            if r['cap'] not in ['20','25']or r['arm']not in ('agreement','plain','combined','ppo') or r['split']=='dual':continue
            s=tuple(int(r[c])for c in 'zxy')
            t=int(r['requests']);ok=int(r['exact']);strict=int(r['strict']);seen=int(r['first'])
            forced=int(r['forced']);leave=int(r['exit'])
            steps=decode(r['path'])
            pos=s;bank={};touched=0;events=[None,None]
            for i in range(t-leave):
                if i:pos=tuple(j+b for j,b in zip(pos,steps[i-1]))
                touched|=max(map(abs,pos))>h-2
                c=a[tuple(j+h for j in pos)];bank[pos]=c
                z,x,y=pos
                left=bank.get((z-1,x,y));right=bank.get((z+1,x,y))
                if left is None or right is None:continue
                if c[17]<=max(left[17],right[17]):continue
                win=int(not any(pos));event=(i+1,win,int(win and not touched))
                if events[1]is None and c[0]>max(left[0],right[0]):events[1]=event
                if events[0]is None and all(q in bank and c[17]>bank[q][17] for q in [(z,x-1,y),(z,x+1,y),(z,x,y-1),(z,x,y+1)]):events[0]=event
                if all(events):break
            pas=int(seen>0 and not forced);timeout=int(forced and not ok)
            assert int(bool(seen))==ok+pas+timeout
            writer.writerow([v,DATES[v],r['split'],r['seed'],r['cap'],r['arm'],*s,ok,strict,int(bool(seen)),pas,timeout,seen or t,t,r['travel'],leave,*(events[0] or (0,ok,strict)),*(events[1]or(0,ok,strict)),max(map(abs,s))])
    return v
if __name__=='__main__':
    from design import check
    check()
    (D/'stops').mkdir()
    with ProcessPoolExecutor(5)as pool:
        for i in pool.map(part,VOLS):print(i,flush=True)

