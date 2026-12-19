from null_check import *
# Independent RNG seed from broad null. Test the initially screened pending 
# cohort, selected by measured templates; diagnostic, not valid post-selection p.
def one(i):
 p=np.load(P/f'base_{i}.npz')['pred'];v=check(i,p,SCEN[0]);actual=verdict(v);rg=np.random.default_rng(2026121728+i)
 rows=[]
 for j in range(199):
  lab,delta,a,b,ag=verdict(check(i,p,SCEN[0],override=null_y(i,rg)))
  rows.append(dict(frame=i,rep=j,verdict=lab,abs_delta=abs(delta),actual_abs_delta=abs(actual[1]),exceeds=int(abs(delta)>=abs(actual[1])),robust_exceeds=int(lab in ('A','B') and abs(delta)>=abs(actual[1]))))
 return rows
if __name__=='__main__':
 f=pd.read_csv(O/'base_frame_results.csv')
 ids=f[f.scenario_consensus.isin(['A','B'])&~f.frame.isin(PREV)].frame.tolist()
 with ProcessPoolExecutor(max_workers=min(6,len(ids))) as ex:
  allr=[r for x in ex.map(one,ids) for r in x]
 df=pd.DataFrame(allr);df.to_csv(O/'candidate_null.csv',index=False)
 print(df.groupby('frame')[['exceeds','robust_exceeds']].sum(),flush=True)
