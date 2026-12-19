"""Shared environment. Run with Python -I -B and TRAVEL_ROOT, SEM_DATA, SEM_WORK as documented."""
import os,sys,hashlib,csv,json,datetime
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
wd=Path(__file__).resolve().parent
repo=Path(os.environ['TRAVEL_ROOT']).resolve()
raw=Path(os.environ['SEM_DATA']).resolve()
cache=Path(os.environ['SEM_WORK']).resolve()/'cache'
ctrl=repo/'control-study'
study=repo/'margin-study'
source=repo/'benchmark/screen/evidence/upstream'
inputs=wd/'inputs'
results=wd/'results'
sys.path[:0]=[str(study),str(ctrl),str(source)]
import numpy as np, cv2
from optics import image_features,hashed
from sem_fastgym import oob_synth as synth
cv2.setNumThreads(1)
assert __debug__
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.datetime.now().astimezone().isoformat()
def csvin(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def csvout(p,rows):
    rows=list(rows)
    with p.open('w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def jwrite(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
volumes={r['volume_id']:r for r in csvin(ctrl/'volumes.csv')}
day={v:r['acquired_date'] for v,r in volumes.items()}
views=sorted(volumes)
days=sorted(set(day.values()))
draws=(0,1,2,3,4)
def width(v):return int(volumes[v]['grid_size'])
def start_list(v):
    h=width(v)//2
    return [(z,x,y) for z in (1-h,h-1) for x in range(1-h,h) for y in range(1-h,h)]
assert len(views)==40 and len(days)==7 and sum(len(start_list(v)) for v in views)==3424

