"""Independent command decoder for all ablations, refits and duration interventions."""
from study import *
import pandas as pd
def decode_table(df,h):
    lengths=df.path.str.len().to_numpy()//2
    assert (lengths+1==df.requests).all()
    cap=int(df.requests.max());lookup=np.array([[i//25-2,i//5%5-2,i%5-2]for i in range(125)],dtype='int16')
    steps=lookup[np.frombuffer(b''.join(bytes.fromhex(t).ljust(cap-1,b'\x3e')for t in df.path),np.uint8).reshape(len(df),cap-1)]
    moved=(steps!=0).sum(axis=2)
    assert (moved<=1).all() and (moved.sum(axis=1)==lengths).all()
    if 'travel'in df:assert np.array_equal(df.travel,np.abs(steps).sum(axis=(1,2)))
    if 'double'in df:assert np.array_equal(df.double,(np.abs(steps)==2).sum(axis=(1,2)))
    start=df[['z','x','y']].to_numpy(dtype='int16')[:,None,:]
    coords=np.concatenate([start,steps],axis=1).cumsum(axis=1,dtype='int16')
    radius=abs(coords).max(axis=2)
    assert np.array_equal(df.exact,radius[:,-1]==0)
    assert np.array_equal(df.strict,(radius[:,-1]==0)&(radius.max(axis=1)<=h))
    if 'exit'in df:assert np.array_equal(df.exit,radius[:,-1]>h+2)
    assert ((radius>h+2).argmax(axis=1)*((radius>h+2).any(axis=1))==lengths*(radius[:,-1]>h+2)).all()
    return len(df)
def audit(v):
    h=len(read(v))//2-2
    count=0
    for p in (D/'ablation'/f'{v}.csv.gz',D/'duration'/f'{v}.csv.gz'):
        df=pd.read_csv(p,dtype={'path':str},keep_default_na=False)
        if 'cap' in df:assert (df.requests+df.probe_cost<=df.cap).all()
        else:assert (df.requests<=25).all()
        for start in range(0,len(df),5000):count+=decode_table(df.iloc[start:start+5000],h)
    return count
def check_other():
    g=pd.read_csv(D/'screen_episodes.csv')
    assert len(g)==13*480
    for _,q in g.groupby(['v','name']):
        assert len(q)==12 and set(map(tuple,q[['z','x','y']].values))==set(sample(q.v.iloc[0]))
    assert (g.exact<=g.native).all() and (g.strict<=g.exact).all() and (g.charged<=25).all()
    d=pd.read_csv(D/'duration_summary.csv').set_index('cap')
    assert d.loc[25,'wins']==420 and d.loc[25,'losses']==0
    a=pd.read_csv(D/'stop.csv').set_index(['split','cap','arm'])
    b=pd.read_csv(D/'ablation_summary.csv').set_index('variant')
    for key in ('exact','strict','requests','exit','travel'):
        assert abs(b.loc['m111',key]-a.loc[('date',25,'agreement'),key])<1e-10
    # Match the independent terminal rescoring to fresh reruns at all primary starts.
    t=pd.concat(pd.read_csv(p) for p in (D/'stress').glob('*.csv')).query("mode=='date'")
    q=pd.read_csv(D/'rescue_events.csv').query("arm=='rescue'").copy()
    assert len(t)==76038 and len(q)==sum(t.cost>0)
    import ast
    q[['z','x','y']]=q.start.map(ast.literal_eval).tolist()
    j=q.merge(t,on=['v','seed','z','x','y'],validate='one_to_one')
    assert len(q)==len(j) and (j.rescued==j.delta).all() and (j.extra==j.cost).all()
    assert not pd.read_csv(D/'convergence.csv').warning.any()
    return len(q)
if __name__=='__main__':
    from design import check
    lock();check()
    with ProcessPoolExecutor(3)as pool:total=sum(pool.map(audit,VOLS))
    print('Ablation and duration paths',total,flush=True)
    for folder in ('refit','sensitivity'):
        n=0
        for p in (D/folder).glob('*.csv'):
            t=pd.read_csv(p,dtype={'path':str},keep_default_na=False)
            for v,b in t.groupby('v'):n+=decode_table(b,len(read(v))//2-2)
        print(folder,n,flush=True);total+=n
    print('Rescue changes verified',check_other())
    print('PASS',total)

