"""Only after a selection receipt exists for each evaluation set."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from infer import load_block,block_at
def score(ds):
 folder=out/ds
 rr=records(ds);provenance=get(folder/'inference.json')
 assert provenance['n']==len(rr)
 for p,h in provenance['hashes'].items():assert digest(folder/p)==h
 if ds!='dev':
  saved=get(folder/'seal.json')
  assert saved["selected"]==digest(folder/"selected.json")
  assert saved['prediction_sha']==digest(folder/'ranking.json') and saved['trained_sha']==digest(out/'trained.json')
 prior={r['image_id']:r for r in rows(root/'starter-reference.csv')if r['ds']==ds}
 assert set(prior)==set(r['image_id']for r in rr)
 learning=load_block(ds,'unet');standard=load_block(ds,'starter')
 values=[];problems=[];assignments=[];audit=[];sensitivity=[]
 started=now();matching.log.clear()
 for ix,r in enumerate(rr):
  ident=r['image_id'];nm=r['nm']
  y=case(r,'xy');graph=edges(y)
  for tag,block in [('unet',learning),('starter',standard)]:
   aa,bb=block_at(block,ix);a=aa[:,:2];b=bb[:,:2]
   before=len(matching.log)
   stats,ia,ib=analyze(a,b,y,graph)
   for method,pts in [('raw',a),('smooth',b)]:
    if nm:
     stats[method+'_mean_nm']=float(nm)*stats[method+'_mean_error_px']if stats[method+'_tp']else None
    else:stats[method+'_mean_nm']=None
    if len(pts)*(len(pts)+3*len(y))<=60000000 and (ds in ('wei','experimental','blur')or ix%40==0):
     z=metrics.localization_metrics(pts,y,2.,float(nm) if nm else None)
     for field,v in z.items():
      c=stats[method+'_'+('mean_nm'if field=='mean_error_nm'else field)]
      assert v==c or np.isclose(v,c,rtol=1.e-9,atol=1.e-10),(ident,method,field,c,v)
     audit.append([ident,tag,method])
   for v in matching.log[before:]:v.update(image_id=ident,detector=tag)
   if tag=='starter':
    for name,val in prior[ident].items():
     if name in ('ds','image_id'):continue
     if not math.isclose(stats[name],float(val),rel_tol=1.e-10,abs_tol=1.e-10):
      problems.append(dict(image_id=ident,field=name,archived=val,current=stats[name]))
   info={q:r[q]for q in ('image_id','group_id','noise','material','nm')}
   values.append(dict(**info,detector=tag,**stats))
   assignments.append(np.column_stack([ia,ib]).astype('int32'))
   if ds in ('wei','experimental','blur'):
    for tol in (1.,3.):
     z,_,_=analyze(a,b,y,graph,tol)
     sensitivity.append(dict(image_id=ident,detector=tag,radius=tol,**z))
  if (ix+1)%1000==0:print('labels',ds,ix+1,flush=True)
 if sensitivity:table(folder/'sensitivity.csv',sensitivity)
 if problems:table(folder/'differences.csv',problems)
 np.savez_compressed(folder/'assignments.npz',pairs=np.concatenate(assignments),offsets=np.cumsum([0]+[len(v)for v in assignments]))
 table(folder/'measurements.csv',values);put(folder/'measurements.json',values)
 table(folder/'matching.csv',matching.log)
 put(folder/'scores.json',dict(at=now(),started=started,n=len(rr),table=digest(folder/'measurements.json'),
   split_calls=sum(bool(z['split'])for z in matching.log),ties=sum(z['tied_components_if_split']for z in matching.log),
   archive_differences=len(problems),official_checks=len(audit),official_checks_detail=audit))
 print(ds,len(rr),'images, starter differences',len(problems),'direct comparisons',len(audit),flush=True)
if __name__=='__main__':
 check()
 mode=sys.argv[1]
 assert mode in ('dev','test')
 for ds in (['dev'] if mode=='dev'else['synthetic','experimental','wei','blur']):score(ds)
