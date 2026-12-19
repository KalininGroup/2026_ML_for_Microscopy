"""Evaluate the two corner finders per read and whether changes of nearest site predict displacement error."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from collections import defaultdict
from statistics import mean

def identify(rec,tag,p,A,B,y,ids):
    name=rec['image_id'];pm=rec['pm']
    cells=np.array(rec['vertices'],int)[:,[4,0,1,2,3]]
    ref=xy_shift(y[cells])*pm
    dist=norm(y[cells[:,1:]]-y[cells[:,0],None,:])
    gap=np.diff(np.sort(dist,axis=1)[:,:2],axis=1).ravel()*pm
    result=[]
    for j,(cloud,side)in enumerate([(A,'a'),(B,'b')]):
        x=cloud[:,:2]
        desired=ids[cells,j]
        exists=desired[:,0]>=0
        center=desired[:,0].clip(min=0)
        neighbors=(np.column_stack([p['raw'][:,1:],p['fifth']]) if j==0 else p['nearest_b'])[center]
        template=p['template_'+side][center]
        def ok(v):return exists&(desired>=0).all(1)&(np.sort(v,axis=1)==np.sort(desired[:,1:],axis=1)).all(1)
        nearest=neighbors[:,:4]
        replacement=neighbors[:,[0,1,2,4]]
        assert not np.any(ok(nearest)&ok(replacement))
        def error(q):return norm((x[center]-x[q].mean(1))*pm-ref)
        err=error(nearest);swap=error(replacement)
        template_present=exists&(template>=0).all(1)
        idxerr=error(template.clip(min=0))
        variant={}
        for m in ['pooled','narrow']:
            vv=p[m+'_'+side][center]
            variant[m+'_answered']=exists&(vv>=0).all(1)
            variant[m+'_correct']=ok(vv)&(error(vv.clip(min=0))<=10)
        first_ok=((desired[:,1:]==nearest[:,0,None])&(dist<=dist.min(1)[:,None]+1.e-10)).any(1)
        same=ok(nearest);struct=ok(template)
        assert not np.any(struct&~template_present)
        for k,r in enumerate(rec['unit_rows']):
            result.append(dict(image=name,group=rec['group'],tag=tag,cell=int(r),readout=['raw','filtered'][j],
              ref_pm=norm(ref[k]),**{k0:int(v0[k])for k0,v0 in variant.items()},scale_pm=round(pm,8),moment=float(p['angular_'+side]),gap_pm=gap[k],
              kind='missing' if not exists[k] else 'shell' if not same[k] else 'pass' if first_ok[k] else 'flip',
              nn_error=err[k]if exists[k]else '',sub_error=swap[k]if exists[k]else '',
              template_answer=int(template_present[k]),template_match=int(struct[k]),
              template_error=idxerr[k]if template_present[k]else ''))
    return result

def one(v,tol):
    n=len(v)
    r=dict(n=n)
    for k in ('pass','flip','shell','missing'):
        m=[a for a in v if a['kind']==k]
        r[k]=len(m)
        if k!='missing':r[k+'_harm']=sum(a['nn_error']>tol for a in m)
        if k=='pass':r['replacement_harm']=sum(a['sub_error']>tol for a in m)
    r['nn_ok']=sum(a['kind']in ('pass','flip')and a['nn_error']<=tol for a in v)
    r['indexed_ok']=sum(a['template_match']and a['template_error']<=tol for a in v)
    r['indexed_returned']=sum(a['template_answer']for a in v)
    r['indexed_exact']=sum(a['template_match']for a in v)
    r['nn_returned']=n-r['missing']
    return r
def rates(subset,tol=10):
    by=defaultdict(list)
    for a in subset:by[a['image']].append(a)
    results={}
    for group in sorted({v['group']for v in subset}):
        rows=[one(v,tol)for v in by.values()if v[0]['group']==group]
        counts={k:sum(r[k]for r in rows)for k in rows[0]}
        for k in ('nn_ok','indexed_ok','indexed_returned','nn_returned'):
            counts[k+'_rate']=100*mean(r[k]/r['n']for r in rows)
        for k,den in [('pass','pass'),('flip','flip'),('shell','shell'),('replacement','pass')]:
            ratios=[r[k+'_harm']/r[den]for r in rows if r[den]]
            counts[k+'_rate']=100*mean(ratios)if ratios else None
            counts[k+'_windows']=len(ratios)
        counts['active']=counts['flip']>=20 and counts['pass']>=20
        results[group]=counts
    act=[k for k in results if results[k]['active']]
    vals=list(results.values())
    diff=lambda g:results[g]['flip_rate']-results[g]['pass_rate']
    shell=[r['shell_rate']-r['pass_rate']for r in vals if r['shell_rate']is not None and r['pass_rate']is not None]
    return dict(groups=results,active=act,pooled=one(subset,tol),D=mean(diff(g)for g in act)if act else None,
        leave_one_out={g:mean(diff(k)for k in act if g!=k)for g in act}if len(act)>1 else {},
        indexed_pct=mean(r['indexed_ok_rate']for r in vals),nn_pct=mean(r['nn_ok_rate']for r in vals),
        shell_minus_pass=mean(shell)if shell else None,
        veto=any(r['replacement_rate']is None or r['replacement_rate']<90 for r in vals))
def analyze(rows):
    results={}
    for tag in ('unet','starter'):
        for readout in ('raw','filtered'):
            v=[a for a in rows if a['tag']==tag and a['readout']==readout]
            split={}
            for low,high in ((0,5),(5,10),(10,20),(20,float('inf'))):
                split[str(low)]=one([a for a in v if low<=a['gap_pm']<high],10)
            coverage={}
            for low,high in ((0,20),(20,40),(40,60),(60,float('inf'))):
                vals=[a for a in v if low<=a['ref_pm']<high]
                coverage[str(low)]={**one(vals,10),**{m:sum(a[m]for a in vals)for m in ['pooled_answered','pooled_correct','narrow_answered','narrow_correct']}}
            results[tag+'_'+readout]=dict(displacement_bins=coverage,primary=rates(v),pm5=rates(v,5),pm20=rates(v,20),
                fine=rates([a for a in v if a['image']!='sm_7_0']),gap_bins=split)
    table(out/'per-read.csv',rows)
    save(out/'per-read.json',results)
