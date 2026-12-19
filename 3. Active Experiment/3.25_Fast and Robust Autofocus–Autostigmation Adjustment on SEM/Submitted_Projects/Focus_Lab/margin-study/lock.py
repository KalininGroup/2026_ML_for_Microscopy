from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
lock=wd/'protocol.lock.json'
def files():
 return {p.name:sha(p)for p in [wd/'Protocol.md',*[wd/(k+'.py')for k in 'common cache lock policy efficient charged upstream selection experiment gate'.split()]]}
def inputs():
 return {p.relative_to(repo).as_posix():sha(p)for p in [ctrl/'learn.py',ctrl/'optics.py',ctrl/'volumes.csv',*sorted((ctrl/'features').glob('*.npz')),*sorted((ctrl/'controller-results').glob('*.jsonl')),*sorted((up/'sem_fastgym').rglob('*.py')),*sorted((up/'baselines').glob('*.py')),up/'sem_fastgym/data/oob_beam_fits_v1.json',up/'configs/folds_cv5.json']}
def check():
 d=json.loads(lock.read_bytes())
 assert d['files']==files() and d['inputs']==inputs(),'Unrecorded code or data change'
 from baselines import bench
 assert bench.active().accounting=='steps'
if __name__=='__main__':
 assert not any((work/p).exists()for p in ('episodes','pervol','selected.csv'))
 with lock.open('x') as f:json.dump(dict(time=now(),files=files(),inputs=inputs(),source='SEM-FASTGym 95d5048c8623050ba747a8a16940952c23c87350',prior='d632ff7',blind=False),f,indent=2)
 check()
 print(sha(lock))
