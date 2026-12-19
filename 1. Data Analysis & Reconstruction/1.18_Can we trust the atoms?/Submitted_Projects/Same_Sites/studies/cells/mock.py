"""Independent score checks on hand-constructed square cells with no new observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from propose import compute
from evaluate import evaluate,summary,grouped
from libcell import *
point=np.array([[0.,0.],[-9,-9],[9,-9],[9,9],[-9,9],[26,0],[0,26]])
rec=dict(image_id='dummy',group='trial',unit_rows=[0],vertices=[[1,2,3,4,0]],pm=15.625,bad=0,dual=0,duplicates=0,inside=[1])
a=np.column_stack([point,np.ones(len(point))])
for dx in [0.,.5,.75]:
    b=a.copy();b[0,0]+=dx
    ids=np.column_stack([np.arange(len(a))]*2)
    result=evaluate(rec,'fake',compute(a,b),a,b,point,ids)
    assert result[0]['exact']and abs(result[0]['smooth_err']-dx*15.625)<1.e-6
    assert (result[0]['phase']=='usable')==(dx<=.5)
    trial=grouped(result,'fake')
    assert trial['means']['combined']==(100 if dx<=.5 else 0)
    ids[0,0]=-1
    empty=evaluate(rec,'fake',compute(a,b),a,b,point,ids)
    assert empty[0]['phase']=='missing_center' and grouped(empty,'fake')['active']==0
    assert summary(empty)['missing_center']==1
print('Synthetic score controls including an empty field passed')

from corner import identify,one,rates
ids=np.column_stack([np.arange(len(a))]*2)
probe=compute(a,a)
res=identify(rec,'fake',probe,a,a,point,ids)
assert len(res)==2 and all(r['kind']=='pass' and r['nn_error']==0 for r in res)
assert one(res,10)['nn_ok']==2 and rates(res)['D']is None
fake=[]
for i in range(50):
    v=res[0].copy()
    v['kind']='flip' if i<25 else 'pass'
    v['nn_error']=11 if i<=1 else 0
    fake.append(v)
assert abs(rates(fake)['D']-8)<1.e-9
print('Tied closest reference, nominal and empty contrasts checked.')
