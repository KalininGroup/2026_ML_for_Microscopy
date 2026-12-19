"""Offline evaluator. History and held references are not used by replay.py."""
from replay import R,B,H,T,Dataset,sha,scale,dump,ev,np,pd,Path,json
from reliable_sem.benchmark import summarize
from scipy.stats import spearmanr

def write(name,rows):
    pd.DataFrame(rows).to_csv(R/(name+'.csv'),index=False,float_format='%.12g')
def spatial(y,m):
    fp=(m&~y).sum();fn=(~m&y).sum()
    return dict(fp=fp,fn=fn,fp_pp=100*fp/y.size,fn_pp=100*fn/y.size,
                mis=100*(fp+fn)/y.size,iou=(m&y).sum()/(m|y).sum())
def metrics(g):
    a=g[g.accepted]
    cond=lambda key:a.groupby('specimen')[key].mean().mean()
    return dict(n=len(g),mae=g.error_pp.mean(),bias=g.bias.mean(),maximum=g.error_pp.max(),
        hit=g.hit.sum(),fp=g.fp.sum(min_count=1),fn=g.fn.sum(min_count=1),fp_pp=g.fp_pp.mean(),
        fn_pp=g.fn_pp.mean(),mis=g.mis.mean(),iou=g.iou.mean(),common_fp=g.common_fp.mean(),
        common_fn=g.common_fn.mean(),correct=a.hit.sum(),wrong=len(a)-a.hit.sum(),abstain=len(g)-len(a),
        coverage=len(a)/len(g),accepted_mae=cond('error_pp'),pooled_accepted_mae=a.error_pp.mean(),
        accepted_max=a.error_pp.max(),accepted_iou=cond('iou'),accepted_mis=cond('mis'),
        wrong_all=(len(a)-a.hit.sum())/len(g),conditional_wrong=1-cond('hit'),
        pooled_conditional_wrong=1-a.hit.mean(),views=g.views.sum(),cost=g.cost_proxy.sum(),
        rescue=g.rescue.sum(min_count=1),damage=g.damage.sum(min_count=1),
        additional_correct=g.new_correct.sum(min_count=1),additional_wrong=g.new_wrong.sum(min_count=1),
        no_correct_gain=g.no_gain.sum(min_count=1),folds_reporting=a.specimen.nunique())
def main():
    for p,d in json.loads((R/'sealed.json').read_text()).items(): assert sha(p)==d
    records=json.loads((R/'trajectories.json').read_text())
    ds=Dataset('data/processed')
    meta={r['roi']:r for r in ds.regions}
    dec=pd.read_csv('history/v45/decisions.csv').query("policy=='v4.5'").set_index('roi')
    masks={};diagnoses=[]; rows=[]
    for k,r in meta.items():
        y=ds.label(k);ref=100*y.mean()
        hist=np.load('history/'+k+'.npz')
        c={}
        for v in [B,H]:
            a=np.load(R/f'{k}_{v}.npz')
            b,p,q,z=[ev.lift(a[x]) for x in ('base','a','b','coarse')]
            if v==B: assert np.array_equal(b,ev.lift(hist['V4-0']))
            c[v]=spatial(y,b)
            c[v].update(common_fp=100*(b&z&~y).mean(),common_fn=100*(~b&~z&y).mean())
            d=next(t for t in records if t['roi']==k and t['policy']=='HighAll')['low' if v==B else 'high']
            assert np.isclose(100*b.mean(),d['value']) and np.isclose(d['loss']+d['gain'],100*(z!=b).mean())
            diagnoses.append(dict(roi=k,specimen=r['specimen'],scale=scale(k),view=v,
                truth=ref,error=abs(d['value']-ref),bias=d['value']-ref,
                stress_contains=d['lo']<=ref<=d['hi'],donor_fp=100*(b&p&q&~y).mean(),
                donor_fn=100*(~b&~p&~q&y).mean(),**d,**c[v]))
        m=ev.lift(hist['Start']); assert np.isclose(100*m.mean(),dec.loc[k].hard)
        c['old']=spatial(y,m)
        masks[k]=c
    for t in records:
        k=t['roi'];h=t['specimen'];v=t['kept'];y=dec.loc[k].ref_pct
        assert h not in t['donors'] and meta[k]['specimen']==h and t['requested'] in ([B],[B,H])
        assert np.isclose(y,100*ds.label(k).mean())
        assert np.isclose(t['cost'],sum(meta[k]['views'][a]['dwell_s']*1e6*1024**2 for a in t['requested']))
        low=t['low'];firsthit=abs(low['value']-y)<=T
        firstaccepted=low['directional']<=T
        hit=abs(t['value']-y)<=T;yes=t['action']=='Accept'
        qual=t['policy'];pay=len(t['requested'])>1
        change=qual in ('Retry','Licensed') or qual.startswith('Batch')
        extra=dict(rescue=int(hit and not firsthit),damage=int(firsthit and not hit))
        if change:
            extra.update(new_correct=int(yes and hit)-int(firstaccepted and firsthit),
                         new_wrong=int(yes and not hit)-int(firstaccepted and not firsthit),
                         no_gain=int(pay and not (yes and hit and not firstaccepted)))
        rows.append(dict(policy=qual,roi=k,specimen=h,scale=scale(k),prediction_fraction=t['value']/100,
            reference_fraction=y/100,accepted=yes,requested=';'.join(t['requested']),cost_proxy=t['cost'],
            net=low['net'],directional=low['directional'],donor=low['donor'],joint=low['joint'],
            first=t['first'],kept=v,**extra,**masks[k][v]))
    for r in list(rows):
        if r['policy']!='V4-0':continue
        k=r['roi'];a=dec.loc[k]
        for name,flag in [('OldCallsLR',a.action=='Accept'),('DetailControl',r['scale']=='Detail')]:
            rows.append({**r,'policy':name,'first':'retrospective','accepted':flag})
        rows.append(dict(policy='v4.5',roi=k,specimen=r['specimen'],scale=scale(k),
              prediction_fraction=a.estimate/100,reference_fraction=a.ref_pct/100,accepted=a.action=='Accept',
              requested=B,cost_proxy=a.cost,first=a.action,old_rank=a.rank_pp,**masks[k]['old']))
    for m in ['fitted','otsu']:
        for r in pd.read_csv('history/official/'+m+'/roi_results.csv').to_dict('records'):
            # Official masks are recoverable in aggregate from their areas and exact IoU.
            r['policy']=m+'_'+r['policy'];r['scale']=scale(r['roi'])
            u=r['iou'];p=r['prediction_fraction'];q=r['reference_fraction']
            if np.isfinite(u):
                tp=(p+q)*u/(1+u)
                fp=round((p-tp)*1024**2);fn=round((q-tp)*1024**2)
                r.update(fp=fp,fn=fn,fp_pp=100*fp/1024**2,fn_pp=100*fn/1024**2,mis=100*(fp+fn)/1024**2)
            rows.append(r)
    df=pd.DataFrame(rows)
    df['held_out_specimen']=df.specimen
    df['views']=df.requested.str.count(';')+1
    df['bias']=100*(df.prediction_fraction-df.reference_fraction)
    # Use native pp subtraction for the fixed tolerance, never a rounded display value.
    df['error_pp']=df.bias.abs();df['hit']=(df.error_pp<=T).astype(int)
    df['action']=np.where(df.accepted,'Accept','Abstain')
    batch=df[df.policy.str.startswith('Batch')];main=df[~df.policy.str.startswith('Batch')]
    write('roi_results',main);write('batch_roi',batch);write('stress',diagnoses)
    overall=[dict(policy=p,**metrics(g)) for p,g in main.groupby('policy',sort=False)]
    write('comparison',overall)
    for key in ['specimen','scale']:
        write(key,[dict(policy=p,group=s,**metrics(g)) for (p,s),g in main.groupby(['policy',key])])
    # Verify starter-compatible macro metrics, including empty folds.
    official=summarize(main.where(main.notna(),None).to_dict('records'),T)
    for r in overall:
        item=official[r['policy']]
        for name,col in [('mae_pp','accepted_mae'),('wrong_stop_fraction_of_all','wrong_all'),('wrong_stop_fraction_of_accepted','conditional_wrong')]:
            assert (item[name] is None and pd.isna(r[col])) or np.isclose(r[col],item[name])
    (R/'summary.json').write_text(json.dumps(official,default=lambda x:x.item(),indent=2).replace('NaN','null'))
    groups=[]
    for p,g in batch.groupby('policy'):
        _,n,seed=p.split('_')
        groups.append(dict(budget=int(n),seed=int(seed),**metrics(g)))
    b=pd.DataFrame(groups);write('budgets',b)
    assert all(np.allclose(g.cost,g.cost.iloc[0],rtol=0,atol=1e-6) for _,g in b.groupby('budget'))
    write('random_distribution',b[b.seed>=0].groupby('budget')[['cost','mae','correct','wrong','coverage','accepted_mae','no_correct_gain']].agg(['mean','std','min','max']).reset_index())
    curves=[];order=[]
    for p,scores in [('V4-0',['net','directional','donor','joint']),('v4.5',['old_rank'])]:
        g=main[main.policy==p]
        for col in scores:
            for k in range(1,5):
                pick=g.sort_values(col,kind='stable').groupby('specimen').head(k)
                v=g.copy();v['accepted']=v.index.isin(pick.index)
                curves.append(dict(score=col,k=k,**metrics(v)))
            for tag,z in [('All',g),*list(g.groupby('scale'))]:
                good=z[z.hit==1][col].to_numpy();bad=z[z.hit==0][col].to_numpy()
                pairs=bad[:,None]-good
                order.append(dict(score=col,scope=tag,pairs=pairs.size,
                    correctly_ordered=(pairs>0).sum(),ties=(pairs==0).sum(),
                    auc=((pairs>0)+.5*(pairs==0)).mean() if pairs.size else None,
                    rho=spearmanr(z[col],z.error_pp).statistic))
    write('risk_coverage',curves);write('ranking',order)
    d=main[main.policy=='Directional'].set_index('roi')
    additions=[]
    for p in ['HighAll','Retry','Licensed']:
        for r in main[main.policy==p].itertuples():
            k=r.roi;u=d.loc[k]
            additions.append(dict(roi=k,policy=p,requested=r.requested,low_error=u.error_pp,final_error=r.error_pp,
                  rescue=r.rescue,damage=r.damage,more_cost=r.cost_proxy-u.cost_proxy,
                  new_correct=r.new_correct,new_wrong=r.new_wrong,no_gain=r.no_gain,final_action=r.action))
    write('increments',additions)
    print(pd.DataFrame(overall)[['policy','mae','maximum','hit','correct','wrong','coverage','accepted_mae','views','cost','rescue','damage']].round(3).to_string(index=False))
    print(d[['net','directional','donor','bias','action']].round(2))
    print('All LR masks match V4-0. Official aggregation, split, requests, sealed outcomes and budgets verified.')
if __name__=='__main__': main()
