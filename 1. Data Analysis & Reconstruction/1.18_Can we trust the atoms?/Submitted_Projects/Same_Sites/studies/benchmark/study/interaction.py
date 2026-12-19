"""Exploratory analysis after headline results. No tuning. Use rows only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from summarize import resample
def analyse(ds):
 rows0=get(out/ds/'measurements.json')
 U=rows0[::2];S=rows0[1::2]
 labels,gid=np.unique([r['group_id']for r in U],return_inverse=True)
 g=len(labels)
 extra=np.array([v['smooth_fp']-v['raw_fp']for v in U])
 full=len(U)
 def diff(table,key):
  return np.array([v['smooth_'+key]-v['raw_'+key]for v in table])
 def pair(a,b):return float((a-b).mean())
 def stats(ix):
  fields={}
  for tag,seq in [('unet',U),('starter',S)]:
   def tot(k):return sum(seq[j][k]for j in ix)
   f=lambda p:2*tot(p+'_tp')/(tot(p+'_n')+tot('refs'))
   fields[tag]=f('smooth')-f('raw')
   fields[tag+'_macro']=float(np.mean(diff(seq,'f1')[ix]))
  return fields|dict(n=len(ix),contrast=fields['unet']-fields['starter'],macro_contrast=fields['unet_macro']-fields['starter_macro'])
 ids=np.arange(full);ans=stats(ids)
 for tag,X in [('unet',U),('starter',S)]:
  df=diff(X,'f1')
  ans[tag+'_direction']=[int((df>0).sum()),int((df==0).sum()),int((df<0).sum())]
  ans[tag+'_median']=float(np.median(df))
  ans[tag+'_group_mean']=float(np.mean([df[gid==i].mean()for i in range(g)]))
  ans[tag+'_lost_at_least_one']=sum(v['lost']>0 for v in X)
 if ds in ('wei','synthetic'):
  W,_,_=resample(U)
  def pooling(t):
   def tot(k):return W@np.bincount(gid,weights=[v[k]for v in t])
   def f(tag):return 2*tot(tag+'_tp')/(tot(tag+'_n')+tot('refs'))
   return f('smooth')-f('raw')
  ans['contrast_interval']=np.percentile(pooling(U)-pooling(S),[2.5,97.5]).tolist()
 if ds=='wei':
  for name,z in [('omit_largest_excess5',ids[~np.isin(ids,np.argsort(-extra)[:5])]),('singletons',ids[np.bincount(gid)[gid]==1])]:
   ans[name]=stats(z)
  ans['five_largest']=[(U[i]['image_id'],int(extra[i]))for i in np.argsort(-extra)[:5]]
  ans['share']=float(sum(v[1]for v in ans['five_largest'])/extra.sum())
  ans['omission_range']=[min(z),max(z)]if (z:=[stats(ids[gid!=i])['unet'] for i in range(g)]) else []
  extra_rows=[]
  for key,sel in [('below8',lambda pm:pm<8),('8to15',lambda pm:8<=pm<=15),('above15',lambda pm:pm>15)]:
   ind=[i for i in ids if sel(float(U[i]['nm'])*1000)]
   extra_rows.append(dict(band=key,extra_fp=int(extra[ind].sum()),**stats(ind)))
  table(root/'pixel-bands.csv',extra_rows)
 return ans
if __name__=='__main__':put(root/'interaction.json',{ds:analyse(ds)for ds in ('synthetic','experimental','wei')})
