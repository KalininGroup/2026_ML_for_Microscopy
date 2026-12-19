"""Verify the frozen settings, input hashes, selection counts and budgets without running a model."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from predict import sets,models,P,Q
from summarize_pair import loadtable
def check_files():
 token=sha(root/'Lock.json')
 for f,h in get(root/'Lock.json')['files'].items():assert sha(root/f)==h,f
 for tag in ['','external-']:
  p=out/(tag+'predictions-seal.json' if not tag else 'external-seal.json')
  if not p.exists() and tag:continue
  q=get(p)
  assert q['lock']==token
  for f in q['results']:assert sha(out/f['file'])==f['sha']
  scored=get(out/(tag+'scored.json'))
  assert scored['lock']==token and scored['start']>=q['finished'] and scored['table']==sha(out/(tag+'fields.csv'))
  rr=loadtable(tag+'fields.csv')
  for ds in (sets if not tag else ['bfo']):
   for det in models:
    folder=out/ds
    rows=[r for r in rr if r['dataset']==ds and r['detector']==det]
    with np.load(folder/(det+'-predictions.npz'),allow_pickle=False)as z:
     names=z['names'];cut=z['cuts'];p=z['pm'];t=z['qm'];dist=z['change'];e=z['e'];links=z['link']
     assert [r['image']for r in rows]==names.tolist() and len(set(names))==len(names)
     assert np.array_equal((p&1)>0,dist<=-.5)
     assert len(p)==len(e)==len(t)==len(links)==cut[-1]
     assert np.all(e[:,0]<e[:,1])
     assert np.array_equal(np.isfinite(dist),(links>=0).all(axis=1))
     assert not np.any((links[:,0]==links[:,1])&np.isfinite(dist))
     for i,r in enumerate(rows):
      sl=slice(cut[i],cut[i+1])
      assert r['k']==min(10,r['raw_proposals'])
      assert r['lost']>=r['reachable']>=r['q_ceiling']
      for arr,methods,key in [(p,P,'n'),(t,Q,'k')]:
       for j,method in enumerate(methods):
        n=int(np.sum((arr[sl]&(1<<j))!=0))
        assert n==r[key]and n>=r[method]>=0
    if (folder/(det+'-labels.npz')).exists():
     with np.load(folder/(det+'-labels.npz'),allow_pickle=False)as lab:
      assert lab['valid'].sum()==sum(r['valid_proposals']for r in rows)
      assert np.all(~lab['miss']|lab['valid'])
      harm=(lab['derror']>=.5)&(np.abs(dist)>=.5)
      assert harm.sum()==sum(r['harms']for r in rows)
      for j,method in enumerate(P):
       assert ((p&(1<<j)>0)&harm).sum()==sum(r[method]for r in rows)
      for j,method in enumerate(Q):
       assert ((t&(1<<j)>0)&lab['miss']).sum()==sum(r[method]for r in rows)
    print(ds,det,len(rows),len(e),'proposals',flush=True)
 if (root/'Archive.json').exists():
  for f,h in get(root/'Archive.json')['files'].items():assert sha(root/f)==h,f
 print('Verified',token,flush=True)
if __name__=='__main__':check_files()
