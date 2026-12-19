"""Paired, group-preserving comparisons of equally sized selections."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from methods import good
def sumrows(a,cut):
 x=np.r_[0,np.cumsum(a)]
 return x[cut[1:]]-x[cut[:-1]]
def counts(arr,cut):
 return sumrows(np.asarray(arr,dtype=int),cut)
def byfield(ranks_v,labels,pct):
 cuts=labels['cut'];n=np.diff(cuts);accepted=(pct*n+99)//100
 w=np.repeat(accepted,n)
 ok=good(labels);conserved=labels['same']&labels['adjacent'];site=labels['sites']
 assert np.all(~conserved|site)
 oracle=np.minimum(counts(ok,cuts),accepted)
 result={'n':n,'accepted':accepted,'ceiling':oracle}
 for k,rank in ranks_v.items():
    if k in ('k','cut'):continue
    ix=rank<=w
    assert np.array_equal(counts(ix,cuts),accepted)
    for name,y in [('usable',ok),('identity',conserved),('raw_two',site),('adjacent',labels['adjacent']),('same',labels['same']),
                   ('strict',good(labels,.25)),('loose',good(labels,1.)),('position',labels['same']&(labels['worst']<=1.)),
                   ('any_pair',labels['same']&(np.abs(labels['smerr'])<=.5))]:
        result[k+'_'+name]=counts(ix&y,cuts)
    result[k+'_sumerr']=sumrows(np.where(ix&conserved,np.abs(labels['smerr']),0.),cuts)
    assert np.all(result[k+'_usable']<=oracle)
 for name,y in [('usable',ok),('identity',conserved),('raw_two',site),('adjacent',labels['adjacent']),('same',labels['same']),
                   ('strict',good(labels,.25)),('loose',good(labels,1.)),('position',labels['same']&(labels['worst']<=1.)),
                   ('any_pair',labels['same']&(np.abs(labels['smerr'])<=.5))]:
    result['uniform_'+name]=accepted*counts(y,cuts)/np.maximum(1,n)
 result['uniform_sumerr']=accepted*sumrows(np.where(conserved,np.abs(labels['smerr']),0.),cuts)/np.maximum(1,n)
 return result
def test(d,groups,methods,key='usable',boot=False,subset=None):
    if subset is None:subset=np.ones(len(groups),bool)
    g,rev=np.unique(np.array(groups)[subset],return_inverse=True)
    total=lambda a:np.bincount(rev,weights=d[a][subset],minlength=len(g))
    n=total('accepted');a=n>0
    if not a.any():return None
    h=np.array([total(k+'_'+key) for k in methods]).T
    rate=100*h[a]/n[a,None]
    r=rate.mean(0)
    best=int(np.argmax(r[1:]))+1
    ph=h.sum(0);pooled=100*ph/n.sum()
    delta=rate[:,0:1]-rate[:,1:]
    m=dict(total_groups=len(g),active_groups=int(a.sum()),fields=int(subset.sum()),empty=int((d['n'][subset]==0).sum()),
           candidates=int(total('n').sum()),accepted=int(n.sum()),best=methods[best],hits=dict(zip(methods,ph.tolist())),
           group_pct=dict(zip(methods,r.tolist())),pooled_pct=dict(zip(methods,pooled.tolist())),
           effect_pp=float(r[0]-r[best]),pooled_effect_pp=float(pooled[0]-pooled[1:].max()),
           gain_by_rival_pp=dict(zip(methods[1:],delta.mean(0).tolist())),wins=int((delta[:,best-1]>0).sum()),
           ties=int((delta[:,best-1]==0).sum()),losses=int((delta[:,best-1]<0).sum()))
    if key=='usable':
        cap=total('ceiling')
        m['headroom_pp']=float(100*np.mean(cap[a]/n[a])-r[best])
        m['ceiling_hits']=int(cap.sum())
        m['informative_groups']=int(np.sum((h[a,1:].min(1)<cap[a])|(h[a,0]<cap[a])))
    if boot:
        rng=np.random.default_rng(118)
        result=[]
        for _ in range(50):
            chosen=rng.integers(0,len(g),size=(200,len(g)))
            W=np.zeros((len(chosen),len(g)),np.int32)
            np.add.at(W,(np.arange(len(chosen))[:,None],chosen),1)
            den=W[:,a].sum(1)
            z=den>0
            result.append((W[z][:,a]@delta)/den[z,None])
        v=np.vstack(result)
        m['draws']=len(v)
        m['interval']=np.quantile(v.min(1),[.025,.975]).tolist()
        m['against_each']={k:np.quantile(v[:,i],[.025,.975]).tolist()for i,k in enumerate(methods[1:])}
    return m
def summarize():
    lock=locked()
    record=get(out/'scored.json')
    assert record['lock']==lock and H(out/'predictions.json')==record['seal']
    for rec in (record,get(out/'predictions.json')):
        for k,h in rec['files'].items():assert H(out/k)==h,k
    report={};detail=[];curves=[];sub=[];stage=[]
    for ds in sets[1:]:
        rr=idx(ds)
        groups=[r['group_id']for r in rr]
        for tag in tags:
            k=ds+'/'+tag
            pred=readnp(out/ds/(tag+'-ranks.npz'))
            labs=readnp(out/ds/(tag+'-scoring.npz'))
            methods=[m for m in pred if m not in ('k','cut')]+['uniform']
            assert methods[0]=='pixels'
            cols=['usable','identity','raw_two','adjacent','same','strict','loose','position','any_pair','sumerr']
            n=0
            for pct in [10,25,50,75,100]:
                d=byfield(pred,labs,pct)
                if pct==50:
                    for i,r in enumerate(rr):
                        detail.append(dict(dataset=ds,tag=tag,id=r['image_id'],group=r['group_id'],**{kk:v[i]for kk,v in d.items()}))
                for method in methods:
                    g=np.unique(groups)
                    rows=dict(dataset=ds,tag=tag,budget_pct=pct,method=method,fields=len(rr),groups=len(g),empty=int(sum(d['n']==0)),
                              linked=d['n'].sum(),accepted=d['accepted'].sum())
                    for col in cols:
                        rows[col]=d[method+'_'+col].sum()
                    n=rows['accepted']
                    normal=rows['identity']
                    rows.update(pooled_pct=100*rows['usable']/n if n else '',mae_same_pairs=rows['sumerr']/normal if normal else '')
                    curves.append(rows)
                a=test(d,groups,methods,boot=(ds in ('wei','synthetic')and pct==50))
                if pct==50:
                    result=dict(primary=a)
                    report[k]=result
                    for y in ('identity','same','raw_two','adjacent','strict','loose','any_pair','position'):
                        result[y]=test(d,groups,methods,key=y)
                    distinct=np.unique(groups)
                    subsets={}
                    if ds=='wei':
                        for j,h in enumerate(sorted(set(g for g in groups if groups.count(g)>1))):
                            subsets['drop_repeat_'+str(j)]=np.array(groups)!=h
                        scales=np.array([1000*float(r['nm'])for r in rr])
                        subsets.update(under8=scales<8,from8to15=(scales>=8)&(scales<=15),over15=scales>15,
                                    drop_prior_two=np.array([r['image_id']not in ('wei-0265','wei-0269')for r in rr]))
                    if ds in ('bfo','wei','synthetic'):
                        tags0=np.array([r['noise']if ds=='synthetic'else r['material']for r in rr])
                        for c in np.unique(tags0):subsets[str(c)]=tags0==c
                    for title,ix in subsets.items():
                        study=test(d,groups,methods,subset=ix,boot=(title=='drop_prior_two'))
                        if not study:continue
                        sub.append(dict(dataset=ds,tag=tag,subset=title,**{j:study[j]for j in ('fields','active_groups','accepted','headroom_pp','effect_pp','pooled_effect_pp','best')},minus_geometry=study['gain_by_rival_pp']['geometry'],lo_geo=study.get('against_each',{}).get('geometry',['',''])[0],hi_geo=study.get('against_each',{}).get('geometry',['',''])[1],**study['group_pct']))
                wave=dict(dataset=ds,tag=tag,budget_pct=pct,best=a['best'] if a else '',effect=a['effect_pp'] if a else '',room=a['headroom_pp'] if a else '',**(a['group_pct']if a else {}))
                stage.append(wave)
    writecsv(out/'field-results.csv',detail);writecsv(out/'group-rates.csv',stage);writecsv(out/'slices.csv',sub)
    writecsv(out/'curves.csv',curves);put(out/'metrics.json',report)
    for k,v in report.items():
        a=v['primary'];print(k,a['best'],round(a['effect_pp'],4),a['hits']['pixels'],a['accepted'])
if __name__=='__main__':summarize()
