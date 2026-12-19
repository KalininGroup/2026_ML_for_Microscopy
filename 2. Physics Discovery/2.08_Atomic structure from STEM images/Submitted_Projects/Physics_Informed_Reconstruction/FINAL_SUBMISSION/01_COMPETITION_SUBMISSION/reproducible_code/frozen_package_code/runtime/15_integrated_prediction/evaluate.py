from export_frame import standard
import sys
sys.path[:0]=['.','11_height_candidate_evaluation']
from audit import *
from scipy.stats import binomtest
def classify(a):
 return np.select([~a.valid,a.lattice==0,a.hit==1,a[ts[2]]==0,a[ts[4]]==0,a.inverted.eq(True),a.xy.ge(.07)&a.xy.ge(a.dz),a.he.ge(.15)&a.dz.ge(.07),a.dz.ge(.07),a.comparable==0],['incomplete','lattice','success','elements / projection','prototype','layer order','in-plane','thickness','internal spacing','c gate'],'other continuous')
def evaluate(n):
 o=dest/str(n);cfg=json.load(open(o/'freeze.json'));key=cfg['method'];d=data();s=pd.read_parquet(o/'ranked.parquet')
 ml=pd.read_parquet('07_model_evaluation/validation_scores.parquet');ml=ml.rename(columns={k:'v1_'+k for k in ml.columns[2:]})
 d=d.merge(ml[['sample_id','candidate_id','v1_ML-original','v1_ML-C','v1_ML-A']],on=['sample_id','candidate_id'],how='left',validate='m:1')
 r=d.merge(s,on=['sample_id','uid'],validate='1:1')
 q=d[d.tag=='R5'];b=d[d.isB].set_index('sample_id').sort_index()
 def select(f,k):
  sub=f.loc[f.groupby('sample_id')[k].idxmax()].set_index('sample_id')
  return pd.concat([sub[b.columns],b.loc[~b.index.isin(sub.index)]]).sort_index()
 runs={'B3':b,'B3_H3':d[d.tag=='BH3'].set_index('sample_id').sort_index(),'R5':select(q.assign(score=-q.R5_rank),'score'),'B5':select(q[q.valid].assign(score=-q.loc[q.valid,'B5_rank']),'score')}
 for k in ['v1_ML-C','v1_ML-original','v1_ML-A']:runs[k]=select(q,k)
 for k in s.columns[2:]:
  if k!='B3' and not k.startswith('out_'):runs[k]=select(r,k)
 runs['ML2']=runs[key];assert runs['ML2'].valid.sum()==473
 old=runs['v1_ML-original'];bad=old.index[~old.valid];assert len(bad)==99
 runs['A']=select(q[q.valid],'v1_ML-original')
 runs['B']=select(d[(d.valid & d.tag.eq('R5'))|d.tag.eq('D0')],'v1_ML-original')
 high=q[q.c.isna()].sort_values('v1_ML-original',ascending=False).groupby('sample_id').head(3)
 ci=r[r.isD].merge(high[['sample_id','candidate_id']],on=['sample_id','candidate_id'])
 new=select(ci,key)
 cc=old.copy();cc.loc[bad]=new.loc[bad];runs['C']=cc
 aud=pd.DataFrame(index=bad);aud['parent']=old.loc[bad].candidate_id;aud['same_parent_possible']=d[d.isD&d.valid].merge(aud.reset_index(),on='sample_id').assign(same=lambda t:t.parent_y==t.candidate_id).groupby('sample_id').same.max() if False else [bool(((ci.sample_id==i)&(ci.candidate_id==j)).any()) for i,j in aud.parent.items()]
 for k in ['A','B','C']:aud[k]=runs[k].loc[bad].uid
 aud['C_direct']=cc.loc[bad].isD&cc.loc[bad].candidate_id.eq(aud.parent);aud['C_B3']=cc.loc[bad].isB;aud.to_csv(o/'incomplete99.csv')
 print('99',aud.same_parent_possible.sum(),aud.C_direct.sum(),aud.C_B3.sum())
 stats=[];pairs=[];sens=[]
 for k,a in runs.items():
  assert a.index.equals(b.index)
  stats.append(dict(model=k,**metrics(a,b)))
  u=a[['uid','tag','hit','matched','valid','rms','xy','dz','he','ve','ce','eq_a','raw_a','op','sign','permutation','comparable',*ts[1:6]]].copy()
  u['reason']=classify(a);u['change']=a.hit-b.hit;u['model']=k;pairs.append(u.reset_index())
  for t in [.025,.05,.075,.1,.15,.2,.3]:
   sens.append([k,t,int(((a.comparable==1)&a.rms.lt(t)).sum()),int(((a.matched==1)&a.rms.lt(t)).sum())])
 p=pd.concat(pairs);p.to_csv(o/'paired.csv',index=False);p[p.model.eq('ML2')&p.hit.eq(0)].to_csv(o/'failures.csv',index=False)
 groups=pd.read_csv(R/'baseline_audit.csv').set_index('sid');pd.concat([p[p.sample_id.isin(groups.index[groups[g]==1])].groupby('model').hit.agg(['size','sum','mean']).assign(group=g) for g in ['weak','extra','low']]).to_csv(o/'subgroups.csv')
 pd.DataFrame(sens,columns=['model','threshold','comparable_hits','gated_hits']).to_csv(o/'sensitivity.csv',index=False)
 df=pd.DataFrame(stats);df.to_csv(o/'summary.csv',index=False);print(df[['model','hits','gain','loss','matched','valid']])
 out=Path('15_integrated_prediction')/str(n);out.mkdir(exist_ok=True)
 ids={(i,a.uid) for i,a in runs['ML2'].iterrows()};pred=[]
 for t in map(json.loads,gzip.open(root/'val/pool.jsonl.gz')):
  if (t['sample_id'],t['uid']) not in ids:continue
  L=np.array(t['L']);c=t['c'];frac=np.c_[np.array(t['xy'])%1,(.5+np.array(t['z'])/c)%1]
  L,frac=standard(L,frac)
  pred.append(dict(sample_id=t['sample_id'],uid=t['uid'],lattice=[[float(x),float(y),0] for x,y in L]+[[0,0,c]],elements=t['elements'],frac=frac.tolist()))
 assert len(pred)==473;(out/'predictions.json').write_text(json.dumps(pred))
if __name__=='__main__':evaluate(int(sys.argv[1]))
