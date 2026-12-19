import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,hashlib,datetime,json,csv,subprocess
import numpy as np
wd=Path(__file__).resolve().parent
repo=Path(os.environ['TRAVEL_ROOT']).resolve()
data=Path(os.environ['SEM_DATA']).resolve()
work=Path(os.environ.get('SEM_WORK',wd)).resolve()
up=repo/'benchmark/screen/evidence/upstream'
ctrl=repo/'control-study'
sys.path[:0]=[str(ctrl),str(up)]
import cv2
cv2.setNumThreads(1)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat()
def csvrows(f):
 with open(f,encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def writecsv(p,rr):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='',encoding='utf8')as f:
  d=csv.DictWriter(f,fieldnames=list(rr[0]))
  d.writeheader();d.writerows(rr)
def save(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,indent=2,default=lambda v:v.item()),encoding='utf8')
dates={r['volume_id']:r['acquired_date'] for r in csvrows(ctrl/'volumes.csv')}
vols=sorted(dates)
days=sorted(set(dates.values()))
assert len(days)==7 and len(vols)==40
if __debug__ is False:raise SystemExit('Do not disable assertions.')

