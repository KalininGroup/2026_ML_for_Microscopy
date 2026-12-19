"""Independent vectorized endpoint and budget check from packed command logs."""
from reliability import *
def verify(v):
    df=table(v);H=len(read(v))//2-2
    lookup=np.array([[i//25-2,i//5%5-2,i%5-2]for i in range(125)],dtype='int16')
    assert df.groupby(['arm','split','cap','seed']).size().eq(len(cases(v))).all()
    assert not df.duplicated(['arm','split','cap','seed','z','x','y']).any()
    assert all(sum(a!=0 for a in lookup[i])==1 for i in set(bytes.fromhex(''.join(df.path))))
    s=df[['z','x','y']].to_numpy(dtype='int16')
    assert np.abs(s).max()<=H
    assert (df.requests<=df.cap).all()
    lengths=df.path.str.len().to_numpy()//2
    assert np.array_equal(lengths+1,df.requests)
    steps=lookup[np.frombuffer(b''.join(bytes.fromhex(p).ljust(49,b'\x3e')for p in df.path),np.uint8).reshape(len(df),49)]
    points=np.concatenate([s[:,None,:],steps],axis=1).cumsum(axis=1,dtype=np.int16)
    cost=np.abs(steps).sum(axis=2)
    assert np.array_equal(df.travel,cost.sum(axis=1))
    rad=np.abs(points).max(axis=2)
    assert (rad[:,-1]==0).astype(int).tolist()==df.forced.tolist()
    assert (rad[:,-1]>H+2).astype(int).tolist()==df.exit.tolist()
    assert np.array_equal((rad>H).sum(axis=1)-(rad[:,-1]>H)*(49-lengths),df.synthetic)
    assert np.array_equal(df.strict,df.exact*(df.synthetic==0))
    assert np.array_equal((rad==0).any(1)*((rad==0).argmax(1)+1),df['first'])
    assert ((df.arm=='ppo')|(df.forced==df.exact)).all()
    cols=['split','seed','cap','z','x','y']
    src=df[df.arm=='agreement'].copy()
    src['index']=src.index
    stop=pd.read_csv(R/'results'/f'{v}_stops.csv.gz')
    z=stop.merge(src[cols+['index']],on=cols,how='left',validate='many_to_one')
    assert len(z)==len(stop)
    j=z['index'].to_numpy(int);t=z.requests.to_numpy(int)-1
    assert (t<=lengths[j]).all() and (t>=7).all()
    assert np.array_equal(z.exact,rad[j,t]==0)
    assert np.array_equal(z.strict,(rad[j,t]==0)&(np.maximum.accumulate(rad,axis=1)[j,t]<=H))
    x=z[(z.method=='ratio')&(z.split=='date')&(z.cap==25)]
    extra=[]
    for _,r in x.iterrows():
        qi=int(r['index']);n=int(r.requests);p=points[qi,n-1,:]
        extra.append([v,r.seed,n,*map(int,p),int(rad[qi,:n].max()>H),int(abs(p[0])==H),int(r.exact)])
    # Compare pre-existing policy/scorer at 25 across every start
    pathmap={(r.split,r.seed,r.arm,r.z,r.x,r.y):r.path for r in df[df.cap==25].itertuples()}
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        for q in csv.DictReader(f):
            if q['cap']=='25' and q['rule'] in ('agreement','combined','plain'):
                assert pathmap[(q['split'],int(q['seed']),q['rule'],*[int(q[k])for k in 'zxy'])]==q['path']
    return v,len(df),len(z),extra
if __name__=='__main__':
    locked();loadlock()
    with ProcessPoolExecutor(4)as pool:res=list(pool.map(verify,VOLS))
    t=pd.DataFrame([x for r in res for x in r[3]],columns=['v','seed','n','z','x','y','margin','edge','exact'])
    print(t.groupby(['v','z','x','y','margin','edge','exact']).size().sort_values().tail())
    t.to_csv(R/'ratio_events.csv',index=False)
    print('Paths checked',sum(r[1] for r in res),'policy events checked',sum(r[2] for r in res),'ratio',len(t),'extrapolated',t.margin.sum())

