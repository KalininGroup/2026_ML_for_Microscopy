from reliability import *
# Explicitly post hoc. Fold a complete offset group together for the two-image comparator.
def zeiss():
    z=pd.read_csv(R/'zeiss.csv')
    out=[]
    for inside,t in z.groupby('inside'):
        for off,g in t.groupby('offset'):
            a=t[t.offset!=off].copy()
            w=1/a.groupby('offset')['delta'].transform('size').values
            x=a.r-a.l
            k=(w*x*a.delta).sum()/(w*x*x).sum()
            pred=np.clip(k*(g.r-g.l),-5,5)
            sign=(g.r-g.l)*g.delta
            out.append(dict(inside=inside,offset=off,win=((sign>0)+.5*(sign==0)).mean(),pair=g.pair.mean(),quad=g.quad.mean(),linear=abs(pred-g.delta).mean(),stay=g.stay.mean(),best3=g.best3.mean()))
    f=pd.DataFrame(out)
    print(f.groupby('inside').mean(numeric_only=True))
    for q,g in f.groupby('inside'):
        for m in ['pair','linear','stay','best3']:
            d=g[m]-g.quad
            print(q,m,int(sum(d>1e-8)),int(sum(d<-1e-8)),round(d.mean(),4),round((d.sum()-d.max())/(len(d)-1),4))
    f.to_csv(R/'zeiss_control.csv',index=False)
def detail():
    z=pd.read_csv(R/'by_seed.csv')
    d=z.query('cap==25 and split=="date" and arm=="agreement"')
    print(d.groupby('seed')[['exact','strict','requests']].mean())
    print(d.groupby('volume')[['exact','strict','requests']].mean().sort_values('exact').head())
    f=pd.read_csv(R/'terminal.csv')
    m=f.groupby(['date','arm'])[['brier','risk']].mean().unstack()
    print('terminal vs prefix Brier wins',sum(m.brier.terminal<m.brier.learned),'vs constant',sum(m.brier.terminal<m.brier.constant))
    change=m.brier.terminal-m.brier.learned;print(change)
    p=pd.read_csv(R/'by_volume.csv')
    t=p.query("split=='volume' and arm in ['agreement','ppo','combined']").copy()
    from signals import FOLDS
    t['fold']=t.volume.map({v:q['fold']for q in FOLDS for v in q['val']})
    t.groupby(['fold','arm','cap'])[['exact','strict','requests']].mean().to_csv(R/'fold.csv')
    f=pd.concat(pd.read_csv(p) for p in (R/'results').glob('*risk.csv.gz')).query("split=='date'")
    print('ratio at issue',f[f.accepted_tau==1].groupby('volume').size())
    print('peak counts',f.groupby('volume').peak.sum().sort_values().tail())
    print('policy rows incl counterfactuals',z.n.sum(),'baseline paths',z[z.arm.isin(['agreement','plain','combined','ppo'])].n.sum())
if __name__=='__main__':zeiss();detail()

