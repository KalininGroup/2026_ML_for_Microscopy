import sys
sys.path[:0]=['.','10_ML2_candidate_pool','12_multi_objective_ranking']
from ml2 import *
from scipy.stats import binomtest
dst=Path('11_height_candidate_evaluation')
def metrics(a,b):
 d=a.hit-b.hit;ok=a[a.comparable==1];n=(d!=0).sum()
 return dict(N=len(a),valid=a.valid.mean(),hits=a.hit.sum(),rate=a.hit.mean(),matched=a.matched.mean(),comparable=len(ok),mean=ok.rms.mean(),median=ok.rms.median(),xy=ok.xy.mean(),z=ok.dz.mean(),z_rms=np.sqrt((ok.dz**2).mean()),mae_a=a.raw_a.mean(),mae_equiv_a=a.eq_a.mean(),mae_c=a.ce.mean(),mae_h=a.he.mean(),mae_v=a.ve.mean(),lattice=a.lattice.mean(),original=a.element_assignment_correct.mean(),extended=a[ts[2]].mean(),layer=a[ts[3]].mean(),wp=a[ts[4]].mean(),gp=a[ts[5]].mean(),gain=(d>0).sum(),loss=(d<0).sum(),p=binomtest(int((d>0).sum()),int(n)).pvalue if n else 1.)
def data():
 x=get('val');y=get('val','targets')
 return pd.concat([x.rename(columns={'dz':'z_dof'}),y.drop(columns=['sample_id','uid','candidate_id'])],axis=1)
def audit(d):
 b=d[d.isB].set_index('sample_id');stats=[];base=d.tag.eq('R5');both=base|d.isB;h=d.isH
 for k,mask in [('R5',base),('R5+B3',both),('plus_ET',both|h),('plus_XY',both|h|d.is_xy),('plus_Z',both|h|d.is_xy|d.is_z),('all',d.valid|~d.valid),('only_valid',d.valid)]:
  a=d[mask];g=a.groupby('sample_id')
  stats.append(dict(pool=k,rows=len(a),complete=a.valid.sum(),unique3d=a[a.valid].drop_duplicates(['sample_id','structure_hash']).shape[0],**g[ts].max().sum().to_dict(),**{str(t):int((a.rms.lt(t)&a.comparable.eq(1)).groupby(a.sample_id).max().sum()) for t in [.025,.05,.075,.1,.15,.2,.3]}))
 pd.DataFrame(stats).to_csv(dst/'oracle.csv',index=False);print(pd.DataFrame(stats)[['pool','complete','matched','hit','0.1']])
 top=d[base&d.valid].sort_values('R5_rank').groupby('sample_id').head(1)
 for prefix,orig in [('B',b),('R',top.set_index('sample_id'))]:
  for j in range(7):
   a=orig if not j else d[d.tag.eq(prefix+'H'+str(j))].merge(orig.reset_index()[['sample_id','candidate_id']],on=['sample_id','candidate_id']).set_index('sample_id').reindex(orig.index)
   assert len(a)==473 and a.hit.notna().all()
   stats0=dict(parent=prefix,method='H'+str(j),**metrics(a,orig))
   stats0['oracle_extra']=int((a.hit.gt(0)&d[both].groupby('sample_id').hit.max().eq(0)).sum())
   yield stats0
if __name__=='__main__':
 d=data();h=pd.DataFrame(list(audit(d)));print(h[['parent','method','hits','matched','gain','loss','mae_c']]);h.to_csv(dst/'height.csv',index=False)
