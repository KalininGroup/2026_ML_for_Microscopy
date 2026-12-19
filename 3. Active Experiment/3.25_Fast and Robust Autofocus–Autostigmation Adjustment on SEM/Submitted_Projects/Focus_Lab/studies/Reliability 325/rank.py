from reliability import *
def retained(score,err):
    n=.9*len(err)
    cutoff=np.sort(score)[::-1][int(n)]
    keep=score>cutoff;ties=score==cutoff
    return (err[keep].sum()+(n-keep.sum())*err[ties].mean())/n
def full():
    data=pd.concat([pd.read_csv(x)for x in sorted((R/'results').glob('*risk.csv.gz'))],ignore_index=True)
    rows=[]
    for (v,d,s,k),g in data.groupby(['volume','date','split','seed']):
        a=g[g.exit==0]
        y=a.exact.values
        assert len(y)>0
        for arm in (['learned','rho','motion','signal','curve','bracket']if s=='date' else ['learned','rho','bracket']):
            x=a[arm].values
            def avg(mask):return mask.sum()/len(g)
            accept=x>=.9
            ece=sum(abs((x-y)[(x>=q/10)&(x<(q+1)/10 if q<9 else x<=1)].sum())for q in range(10))/len(a)
            rows.append(dict(volume=v,date=d,split=s,seed=k,arm=arm,all_error=1-y.mean(),risk=retained(x,1-y),brier=np.mean((x-y)**2),ece=ece,coverage=avg(accept),accepted_error=avg((1-y)*accept),flagged_correct=avg((~accept)*y)))
    t=pd.DataFrame(rows)
    t.to_csv(R/'risk_volumes.csv',index=False)
    m=t.groupby(['volume','date','split','arm']).mean(numeric_only=True).reset_index()
    overall=m.groupby(['split','arm']).mean(numeric_only=True).drop(columns=['seed'])
    overall['risk_at_threshold']=overall.accepted_error/overall.coverage
    overall.to_csv(R/'risk.csv')
    g=data[data.split=='date'];q=g[g.peak==1]
    print('strict peak misses',len(q),'learned flags',sum(q.learned<.9),'ratio never issued',sum(q.accepted_tau==0),'eligible',len(g))
    risk=m[m.split=='date'].groupby(['date','arm']).risk.mean().unstack()
    risk.to_csv(R/'risk_dates.csv')
    z=pd.read_csv(R/'by_volume.csv')
    u=z[(z.split=='date')&(z.cap==25)]
    r=u.groupby(['date','arm'])[['exact','strict','exit','requests','issued','correct_issued']].mean().reset_index()
    r.to_csv(R/'dates.csv',index=False)
    vals={}
    for metric in ('exact','strict','exit','requests'):
        p=u.pivot(index=['date','volume'],columns='arm',values=metric)
        change=p.early-p.agreement
        leave=[change.drop(d,level=0).mean()for d in risk.index]
        vals[metric]=[float(change.mean()),float(change.groupby(level=0).mean().min()),float(min(leave)),float(max(leave))]
    scores=overall.loc['date'].risk
    vals['better_by']=float(scores.drop('learned').min()-scores.learned)
    vals['dates_better']=int((risk.learned<risk.drop(columns=['learned']).min(axis=1)).sum())
    vals['advance_early']=bool(vals['exact'][0]>=-.01 and vals['strict'][0]>=-.01 and vals['requests'][0]<=-1 and vals['exit'][0]<=0 and vals['exact'][1]>=-.03)
    vals['advance_review']=bool(vals['better_by']>=.02 and vals['dates_better']>=6)
    vals['strict_peak']=[int(len(q)),int(sum(q.learned<.9)),int(sum(q.accepted_tau==0))]
    (R/'verdict.json').write_text(json.dumps(vals,indent=2))
    print(vals)
if __name__=='__main__': full()

