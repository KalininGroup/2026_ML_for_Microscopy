"""Prerun check on the 1,280 old starts. No new outcomes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from lock import check
from learn import train,partitions
from efficient import Scope,call,policy,describe
import zipfile
from concurrent.futures import ProcessPoolExecutor
def read(p):return (json.loads(row)for row in p.read_bytes().splitlines())
def test(d):
 tr,te=partitions()['day'+d]
 reg=train(tr)
 records=[r for k in ['day'+d]+['fold'+str(i)for i in range(5)] for r in read(ctrl/'controller-results'/(k+'.jsonl'))if r['volume_id']in te and r['condition']=='open' and r['method']==('hybrid'if k.startswith('day')else 'gradient')]
 count=np.zeros(4,dtype=int)
 for v in te:
  p=work/'cache'/(v+'.npz')
  assert zipfile.ZipFile(p).testzip()==None
  with np.load(p)as q:
   h=int(q['h'])
   assert h in (3,4,5) and q['x'].shape==(2*h+5,)*3+(16,)
   assert np.isfinite(q['x']).all() and np.isfinite(q['blur']).all()
   vals,j=describe(q,reg)
   with np.load(ctrl/'features'/(v+'.npz'))as org:
    assert len(org['xyz'])==(2*h+1)**3
    I=tuple((org['xyz']+h+2).T)
    assert np.array_equal(org['keys'],q['hashes'][I]) and np.array_equal(org['x'],q['x'][I])
  for r in records:
   if r['volume_id']!=v:continue
   ep=Scope(tuple(r['start_offset']),h,50,vals['raw'],j,trace=True)
   hybrid=r['method']=='hybrid'
   rec=call(ep,policy,'learn'if hybrid else 'search')
   assert rec[:3]==r['final_offset'] and rec[3]==r['steps'],(r,rec)
   assert [list(a)for a in ep.path]==[z[0]for z in r['path']] and all(z[0]==z[1]for z in r['path'])
   assert (rec[5]=='exit')==(r['outcome']=='left_area')
   count[int(hybrid)]+=int(rec[:3]==[0,0,0]);count[2]+=int(rec[5]=='exit');count[3]+=1
 return count
if __name__=='__main__':
 check()
 with ProcessPoolExecutor(5)as pool:r=np.sum(list(pool.map(test,days)),0)
 assert list(r)==[425,819,13,2560],r
 print('Archived paths passed',r)
 save(work/'gate.json',dict(finished=now(),legacy_check=r.tolist(),lock=sha(wd/'protocol.lock.json'),cache={v:sha(work/'cache'/(v+'.npz'))for v in vols}))
