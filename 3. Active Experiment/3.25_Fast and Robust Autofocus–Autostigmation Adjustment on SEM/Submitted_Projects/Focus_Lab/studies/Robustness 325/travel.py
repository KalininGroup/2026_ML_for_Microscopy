from benchmark import *
from baselines.tables import ong_counts
from baselines.methods import SIGNS3
def charged(v,t,s,name,cfg,cap):
    h=t['grid_shape'][0]//2
    ep=Recorder(t,tuple(x+h for x in s),cap)
    fn=METHODS[name]['fn']
    try:final,status=ep.finish(fn(ep,cfg,None))
    except episode.LeftArea:status='left_area';final=ep.pos
    except episode.OutOfFrames:status='truncated';final=ep.pos
    # Charge all sensor calls and intermediate motions needed. No intermediate image informs the controller.
    seq=ep.trace[:]
    if final!=seq[-1] and status in ('success','wrong_stop'):seq.append(final)
    travel=1;ext=False
    for p,q in zip(seq,seq[1:]):
        travel+=max(1,sum((abs(b-a)+1)//2 for a,b in zip(p,q)))
        ext |= not ep.inside(q)
    travel+=int(status=='left_area')
    return int(status=='success'),int(status=='success' and travel<=cap),int(status=='success'and travel<=cap and not ext),min(cap,travel)
def job(v):
    h,t=table(v);out=[]
    tuning=json.loads((N/'standard/tuning.json').read_text())
    train=[q for q in VOLS if DATES[v]!=DATES[q]]
    for cap in (25,50):
        for name in ('hill_climb','quadratic_line_search','coordinate_sweep'):
            key=name+str(cap)
            scores=np.array([tuning[g][key]for g in train])
            acc,cost=scores.mean(axis=0).T
            ix=int(np.lexsort((np.arange(len(acc)),cost,-acc))[0])
            p=METHODS[name]['grid'][ix]
            for j,s in enumerate(cases(v)):
                out.append((v,DATES[v],name,ix,cap,*s,*charged(v,t,s,name,p,cap)))
    st=raw(v)
    @functools.lru_cache(None)
    def get(pos):return ong_counts(cv2.medianBlur(st.frame(tuple(i-h-2 for i in pos))[0],3))
    for k in ('P','R12','R34','S12','S34'):t['ong3__'+k]=Dynamic(lambda p,k=k:get(p)[k])
    for ix,signs in enumerate(SIGNS3):
        p=dict(t1_index=6,k=1,t2=.05,t3=2.,t4=1.,signs=signs)
        assert p in METHODS['ong1997']['grid']
        for s in sample(v):out.append((v,DATES[v],'ong1997',ix,25,*s,*charged(v,t,s,'ong1997',p,25)))
    with gzip.open(D/'travel'/f'{v}.csv.gz','xt',newline='')as f:
        w=csv.writer(f);w.writerow('v date arm config cap z x y native sequential strict charged'.split());w.writerows(out)
    return v
def report():
    import pandas as pd
    x=pd.concat([pd.read_csv(p)for p in sorted((D/'travel').glob('*.gz'))])
    assert len(x)==25346*6+40*8*12
    ong=x[x.arm=='ong1997'];use=[x[x.arm!='ong1997']]
    for d,g in ong.groupby('date'):
        train=ong[ong.date!=d].groupby('config').native.mean()
        use.append(g[g.config==train.idxmax()])
    q=pd.concat(use)
    agg=q.groupby(['v','date','cap','arm'])[['native','sequential','strict','charged']].mean()
    agg.to_csv(D/'travel_volumes.csv')
    z=agg.groupby(['cap','arm']).mean()
    z.to_csv(D/'travel_summary.csv')
    print(z)
if __name__=='__main__':
    lock()
    if 'report' not in sys.argv:
        (D/'travel').mkdir()
        with ProcessPoolExecutor(3)as pool:
            for v in pool.map(job,VOLS):print(v,flush=True)
    report()

