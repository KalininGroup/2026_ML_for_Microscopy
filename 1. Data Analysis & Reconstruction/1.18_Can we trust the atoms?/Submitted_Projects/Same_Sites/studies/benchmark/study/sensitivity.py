"""Additional descriptive paired sensitivity analyses. Does not fit models or change the locked decision."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from summarize import resample,pct
def run():
 rr=[];gaps=[]
 for ds in ('dev','synthetic','experimental','wei','blur'):
  data=get(out/ds/'measurements.json')
  U=data[::2];S=data[1::2]
  assert all(a['image_id']==b['image_id']and a['detector']=='unet' and b['detector']=='starter'for a,b in zip(U,S))
  left=ds in ('wei','synthetic')
  if left:
   w,gid,_=resample(U)
  else:w=None;gid=np.arange(len(U))
  def agg(q,h):
   y=np.array([v[h] for v in q],float)
   z=np.bincount(gid,weights=y)
   return z.sum(),(w@z if left else np.array([z.sum()]))
  def ratio2(u,v):
   return np.array([u[0]/v[0],*np.divide(u[1],v[1],out=np.full(len(v[1]),np.nan),where=v[1]>0)]) if v[0]else np.full(1+len(v[1]),np.nan)
  def sum2(u,v):return u[0]+v[0],u[1]+v[1]
  def arm(q,which):
   f=lambda k:agg(q,k)
   return dict(f1=2*ratio2(f(which+'_tp'),sum2(f(which+'_n'),f('refs'))),
    available=ratio2(f(which+'_edges'),f('edges')),matched_px=ratio2(f(which+'_matched_distance_sum_px'),f(which+'_tp')),
    common_spacing_px=ratio2(f(which+'_edge_sum'),f('shared_edges')),common_site_px=ratio2(f(which+'_site_sum'),f('both')))
  arrays={tag+'_'+name:arm(seq,name)for tag,seq in [('starter',S),('unet',U)]for name in ['raw','smooth']}
  for A,B in [('unet_smooth','unet_raw'),('starter_smooth','starter_raw'),('unet_raw','starter_raw'),('unet_smooth','starter_smooth')]:
   for key,x in arrays[A].items():
    if 'common' in key and A.split('_')[0]!=B.split('_')[0]:continue
    y=arrays[B][key];df=x-y
    finite=df[1:][np.isfinite(df[1:])]
    limits=pct(finite)if left and len(finite)else [None,None]
    rr.append(dict(dataset=ds,A=A,B=B,metric=key,value_A=x[0],value_B=y[0],delta=df[0],lower=limits[0],upper=limits[1],draws=len(finite)if left else 0))
  for tag,Z in [('starter',S),('unet',U)]:
   valid=[r for r in Z if r['pass_f1']and r['raw_edges']>0]
   eligible=[r for r in Z if r['raw_edges']>0]
   gaps.append(dict(dataset=ds,detector=tag,n=len(Z),raw_support=len(eligible),pass_count=sum(v['pass_f1']for v in Z),pass_support=len(valid),
     zero_supported_passes=sum(v['pass_f1'] and not v['raw_edges']for v in Z),pass_any=sum(v['lost']>0 for v in valid),
     affected_groups=len({v['group_id']for v in valid if v['severe']}),pass_severe=sum(v['severe']for v in valid),
     usable=sum(v['usable']for v in Z),per_frame_gain=sum(v['smooth_edges']>v['raw_edges']for v in Z),
     per_frame_equal=sum(v['smooth_edges']==v['raw_edges']for v in Z),per_frame_loss=sum(v['smooth_edges']<v['raw_edges']for v in Z)))
 table(root/'paired-diagnostics.csv',rr)
 table(root/'support.csv',gaps)
if __name__=='__main__':run()
