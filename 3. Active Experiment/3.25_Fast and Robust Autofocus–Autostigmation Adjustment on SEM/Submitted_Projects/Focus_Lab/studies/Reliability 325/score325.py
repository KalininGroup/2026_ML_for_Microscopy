from reliability import *
MET=['exact','strict','requests','exit','travel','reversals','extra','forced']
def evaluate(v):
    df=table(v);h=len(read(v))//2-2;a=read(v)
    ix=arr(v,'index');ix=ix[ix[:,3]==0]
    X=arr(v,'X');rho=arr(v,'rho')
    arm_rows=[];forecasts=[]
    flags=df.loc[ix[:,0],'split'].to_numpy()
    for split,folds in groups().items():
        if split not in flags:continue
        fold=next(q for q in folds if v in q['val'])['fold']
        root=R/'pred'/f'{split}_{fold}'
        models=dict(np.load(root/(v+'.npz')))
        tau=json.loads((root/'settings.json').read_text())['threshold']
        for i,b,n,_ in ix[flags==split]:
            r=df.iloc[i];j=b+n-1;end=j+1
            base=(v,r.date,split,r.seed,r.cap,r.z,r.x,r.y)
            steps=decode(r.path);s=(r.z,r.x,r.y)
            scores=models['learned'][b:end]
            def first(mask):return int(np.argmax(mask)) if mask.any()else -1
            br=rho[b:end];isbr=np.isfinite(br)
            times=dict(early=first(scores>=.98),ratio=first(br<=tau),bracket=first(isbr))
            if split=='date' and r.cap==25:
                for t in ('signal','curve','motion'):times[t]=first(models[t][b:end]>=.98)
            for name,q in times.items():
                if q<0 or X[b+q,0]<8:continue
                k=int(X[b+q,0]);m=motion(s,steps[:k-1],h)
                assert not m[1]
                arm_rows.append((*base,name,k,m[0],int(m[0] and not m[2]),m[3],m[4],m[6],m[0],0))
            if r.cap!=25:continue
            bad=0
            if not r.exact and not r.exit and not r['first']:
                pos=np.array(s)+np.sum(steps,axis=0)
                c=pos+h+2;pts=c+np.vstack((np.eye(3,dtype=int),-np.eye(3,dtype=int)))
                if pts.min()>=0 and pts.max()<len(a):bad=int(all(a[tuple(p)][17]<a[tuple(c)][17]for p in pts))
            # Exits are known failures and excluded from ranking of remaining stops.
            forecasts.append((*base,r.exact,r.strict,r.exit,r.requests,bad,*[models[k][j] if k in models else -1 for k in ('learned','motion','signal','curve')],
                int(isbr[-1]),float(1/(1+br[-1])),int(times['ratio']>=0),float(tau)))
    idc='volume date split seed cap z x y'.split()
    stops=pd.DataFrame(arm_rows,columns=idc+'method requests exact strict travel reversals extra forced exit'.split())
    fc=pd.DataFrame(forecasts,columns=idc+'exact strict exit requests peak learned motion signal curve bracket rho accepted_tau tau'.split())
    fc.to_csv(R/'results'/f'{v}_risk.csv.gz',index=False)
    stops.to_csv(R/'results'/f'{v}_stops.csv.gz',index=False)
    agg=[]
    for (sp,k,c,method),g in df.groupby(['split','seed','cap','arm']):
        met=g[MET].mean().to_dict()
        assert len(g)==len(cases_cache[v]) if v in cases_cache else True
        agg.append([v,DATES[v],sp,k,c,method,len(g),*met.values(),1.,met['exact'],0,0])
        if method!='agreement':continue
        for key in ['early','ratio','bracket']+(['motion','signal','curve']if sp=='date' and c==25 else []):
            z=stops[(stops.split==sp)&(stops.seed==k)&(stops.cap==c)&(stops.method==key)].set_index(['z','x','y'])
            base=g.set_index(['z','x','y'])[MET]
            q=base.copy()
            if len(z):q.loc[z.index,MET]=z[MET]
            diff=q.exact-base.exact
            agg.append([v,DATES[v],sp,k,c,key,len(g),*q.mean().values,len(z)/len(g),z.exact.sum()/len(g),int((diff>0).sum()),int((diff<0).sum())])
    return agg
cases_cache={}
def job(v):
    cases_cache[v]=cases(v);return evaluate(v)
if __name__=='__main__':
    locked();loadlock()
    (R/'results').mkdir()
    with ProcessPoolExecutor(6)as pool:
        out=[]
        for i,x in enumerate(pool.map(job,VOLS)):
            out+=x;print(i,flush=True)
    s=pd.DataFrame(out,columns=['volume','date','split','seed','cap','arm','n',*MET,'issued','correct_issued','gains','losses'])
    s.to_csv(R/'by_seed.csv',index=False)
    means=s.groupby(['volume','date','split','cap','arm'])[[*MET,'issued','correct_issued']].mean().reset_index()
    means.to_csv(R/'by_volume.csv',index=False)
    m=means.groupby(['split','cap','arm'])[[*MET,'issued','correct_issued']].mean()
    m['precision']=m.correct_issued/m.issued
    m.to_csv(R/'summary.csv');print(m.loc['date',25,:].round(4).to_string())

