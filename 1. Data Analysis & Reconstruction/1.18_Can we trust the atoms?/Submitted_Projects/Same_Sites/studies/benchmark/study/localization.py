"""Supplementary localization statistics from the locked matches. No new matching or model fitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from infer import load_block, block_at
def calculate(ds):
 folder=out/ds
 frames=get(folder/'measurements.json')
 with np.load(folder/'assignments.npz',allow_pickle=False) as dat:
  pairs,offsets=dat['pairs'],dat['offsets']
 blocks={k:load_block(ds,k) for k in ('starter','unet')}
 dist=defaultdict(list)
 for i,r in enumerate(records(ds)):
  y=case(r,'xy')
  for ix in [2*i,2*i+1]:
   row=frames[ix]
   assert row['image_id']==r['image_id']
   model=row['detector']
   refs=pairs[offsets[ix]:offsets[ix+1]]
   for col,(mode,a) in enumerate(zip(['raw','smooth'],block_at(blocks[model],i))):
    ids=refs[:,col]
    keep=ids>=0
    err=np.linalg.norm(a[ids[keep],:2]-y[keep],axis=1)
    assert len(err)==row[mode+'_tp']
    if len(err):
     assert err.max()<=2.+1e-10
     assert np.isclose(err.mean(),row[mode+'_mean_error_px']) and np.isclose(np.median(err),row[mode+'_median_error_px'])
    dist[model,mode].append(err)
 for (model,mode),v in dist.items():
  values=np.concatenate(v)
  yield dict(dataset=ds,detector=model,view=mode,n_images=len(v),without_match=sum(len(z)==0 for z in v),
             matched=len(values),mean_px=values.mean(),median_px=np.median(values),p95_px=np.percentile(values,95))
if __name__=='__main__':
 check()
 table(root/'localization.csv',[row for ds in ('dev','synthetic','experimental','wei','blur') for row in calculate(ds)])
