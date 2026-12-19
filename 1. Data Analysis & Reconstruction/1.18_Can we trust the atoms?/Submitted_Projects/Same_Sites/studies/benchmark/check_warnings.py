"""Cross-check every image including exact boundary behavior. Uses only Python's standard library."""
from pathlib import Path
import tempfile,sys,csv,hashlib
from collections import Counter
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p))
from review_peaks import scan,flags
def read(file):
 with file.open(newline='',encoding='utf-8-sig') as f:yield from csv.DictReader(f)
def main():
 if not __debug__:raise ValueError('Run without -O')
 assert list(flags([(0,0)],[(4,0)]))==[]
 assert list(flags([(0,0)],[(3,3)]))[0][0]==0
 assert list(flags([],[(4,0)]))==[]
 assert list(flags([(0,0)],[]))[0][2]==float('inf')
 for malformed in [[(float('nan'),0)],[(0,1,1)]]:
  try:list(flags(malformed,[(4,0)]))
  except ValueError:pass
  else:raise AssertionError
 with tempfile.TemporaryDirectory(dir=p) as temp:
  for domain in ['experimental','ladder']:
   q=p/'evidence/atoms/results'/domain/'predictions.csv'
   out=Path(temp)/(domain+'.csv')
   n,k=scan(q,out)
   total=Counter(row['image_id'] for row in read(out))
   expected={x['image_id']:int(x['review']) for x in read(p/'checks'/(domain+'_check.csv')) if x['method']=='beyond4'}
   assert set(total)<=set(expected) and all(total[fr]==v for fr,v in expected.items()) and n==len(expected)
   cf={(s['image_id'],int(s['raw_index'])) for s in read(out)}
   assert len(cf)==k
   if domain=='experimental':
    assert cf=={(s['image_id'],int(s['raw_index'])) for s in read(p/'checks/experimental_flags.csv') if int(s['flag'])}
   print(domain,n,k,'OK',flush=True)
if __name__=='__main__':main()
