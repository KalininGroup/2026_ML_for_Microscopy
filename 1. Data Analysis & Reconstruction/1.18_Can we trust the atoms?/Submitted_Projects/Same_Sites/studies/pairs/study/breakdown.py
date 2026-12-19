"""Post-score error decomposition. Never change selection or tune thresholds."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
sys.path.insert(0,str(root))
from sources import fields,old_labels,labels_ext
from score import readpred
from scipy.spatial import cKDTree
def run():
 lock()
 if not (out/'external-scored.json').exists():raise FileNotFoundError('External evaluation required')
 fields_out=[]
 for ds in ('wei','bfo','experimental','synthetic'):
  for tag in ('unet','starter'):
   names=tab(out/('fields.csv'if ds!='bfo'else'external-fields.csv'))
   records={r['image']:r for r in names if r['dataset']==ds and r['detector']==tag}
   if ds=='bfo':orig=get(out/'external/registration.json')['origin']
   else:decoder=old_labels(ds,tag)
   if ds!='synthetic':
    with np.load(out/ds/(tag+'-labels.npz'),allow_pickle=False) as dat:labels={k:dat[k]for k in dat.files}
   ix=0
   for (name,g,A,B),(name2,p) in zip(fields(ds,tag),readpred(ds,tag),strict=True):
    assert name==name2
    if ds=='bfo':y,ids=labels_ext(name,A,B,orig)
    else:y,ids,_=next(decoder)
    # Independent reference graph via nearest distance including ties, no array from the first graph.
    raw=np.full(len(A),-1)
    valid=np.flatnonzero(ids[:,0]>=0)
    raw[ids[valid,0]]=valid
    e=p['e']
    pair=raw[e].astype(int)
    ok=(pair>=0).all(1)
    if len(y)>1:
     d=cKDTree(y).query(y,k=2)[0][:,1]
     length=np.linalg.norm(y[pair[:,0]]-y[pair[:,1]],axis=1)
     adjacent=ok&(length==np.maximum(d[pair[:,0]],d[pair[:,1]]))
    else:adjacent=np.zeros(len(e),bool);length=np.zeros(len(e))
    # For exact nearest ties use the union of either endpoint direction.
    kept=adjacent&(ids[pair,1]>=0).all(1)
    same=kept&(ids[pair,1]==p['link']).all(1)
    lost=adjacent&~kept
    # Compute harm from the signed raw error identity, not from either absolute error.
    change=p['change']
    raw_error=p['length']-length
    harm=same&(np.abs(change)>=.5)&(np.sign(change)*raw_error>=(.5-np.abs(change))*.5)
    truths={'raw_unmatched':~ok,'not_neighbors':ok&~adjacent,'disappeared':lost,'other_link':kept&~same,
      'worse':harm,'improved':same&~harm&(np.abs(raw_error+change)-np.abs(raw_error)<=-.5),
      'small_change':same&~harm&(np.abs(raw_error+change)-np.abs(raw_error)>-.5)}
    if ds!='synthetic':
     chunk=slice(ix,ix+len(e));ix+=len(e)
     assert np.array_equal(adjacent,labels['valid'][chunk]) and np.array_equal(lost,labels['miss'][chunk])
    r=records[name]
    assert int(float(r['harms']))==int(harm.sum()),(ds,tag,name)
    assert int(float(r['reachable']))==int(lost.sum())
    for method,mask in [('contract',p['change']<=-.5),('absolute',(p['pm']&2)>0),('weighted',(p['qm']&1)>0)]:
     row={k:int(np.sum(mask&v))for k,v in truths.items()}
     assert sum(row.values())==int(mask.sum())
     assert row['worse'if method!='weighted'else'disappeared']==int(float(r[method]))
     fields_out.append(dict(set=ds,tag=tag,field=name,method=method,slots=int(mask.sum()),**row))
 totals=[]
 for ds,tag,method in sorted({(r['set'],r['tag'],r['method'])for r in fields_out}):
  rr=[x for x in fields_out if (ds,tag,method)==(x['set'],x['tag'],x['method'])]
  t=dict(set=ds,tag=tag,method=method,**{k:sum(r[k]for r in rr)for k in ['slots',*truths.keys()]})
  totals.append(t)
  if tag=='unet' and ds in ('wei','bfo'):print(t)
 table(root/'breakdown.csv',totals)
 table(root/'breakdown-fields.csv',fields_out)
if __name__=='__main__':run()
