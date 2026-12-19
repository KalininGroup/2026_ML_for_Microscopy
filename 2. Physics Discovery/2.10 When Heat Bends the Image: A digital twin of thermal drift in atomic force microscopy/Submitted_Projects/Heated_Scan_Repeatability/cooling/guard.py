"""Private one-run controls. No imports from past trials or scientific archives."""
import os,sys,time,hashlib,json,resource,signal,subprocess,re,shutil,csv,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'study'
JOBS=('trial',)
THREADS=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS')
OPEN=datetime.datetime.fromisoformat('2026-12-17T14:33:49-07:00').timestamp()
LIMIT=datetime.datetime.fromisoformat('2026-12-17T18:37:00-07:00').timestamp()
CPU=825
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,doc):
    with p.open('x') as f:json.dump(doc,f,allow_nan=False,indent=2,sort_keys=True)
def read(p):return json.loads(p.read_text())
def table(p,data):
    assert len(data)
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def to_npz(path,**fields):
    import numpy as np
    with path.open('xb') as f:np.savez(f,**fields)
def seal(path,inputs):
    with path.open('x') as f:
        for p in sorted(inputs):
            assert p.is_file() and not p.is_symlink()
            print(sha(p),p.relative_to(path.parent),sep='  ',file=f)
def inventory(path):
    book={}
    for row in path.read_text().splitlines():
        d,n=row.split('  ',1);q=path.parent/n
        assert q.resolve().is_relative_to(path.parent.resolve()) and not q.is_symlink() and q not in book
        book[q]=d
    assert book
    return book
def verify(path):
    items=inventory(path)
    for p,d in items.items():assert sha(p)==d,p
    return items
def fetch(path,book):
    import numpy as np
    assert sha(path)==book[path]
    with np.load(path,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def cpu():return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
def host():
    assert __debug__ and os.getpriority(os.PRIO_PROCESS,0)>=19 and Path.cwd()==ROOT
    assert all(os.environ.get(q)=='1' for q in THREADS)
    assert not (ROOT/'STOP').exists() and not (ROOT.parent/'STOP').exists()
def health():
    host()
    disk=shutil.disk_usage(ROOT).free/2**30
    assert disk>=110
    def call(*args):return subprocess.check_output(args,text=True,timeout=5)
    t=call('/usr/bin/pmset','-g','therm');b=call('/usr/bin/pmset','-g','batt')
    ac="'AC Power'" in b
    pc=re.findall(r'InternalBattery[^\n]*?\s(\d+)%',b)
    assert ac or ("'Battery Power'" in b and len(pc)==1 and int(pc[0])>30)
    assert 'No thermal warning' in t and 'No performance warning' in t
    assert call('/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level').strip()=='1'
    print('healthy UTC',int(time.time()),'CPU',round(cpu(),2),'AC',ac,'charge',pc,'free GiB',round(disk,1),flush=True)
def live():
    host()
    assert OPEN<=time.time()<min(float(os.environ['THERM_LIMIT']),LIMIT)-6
def gate():
    host()
    verify(ROOT/'design.sha256')
def start(stage):
    gate();live()
    assert sha('design.sha256')==os.environ['THERM_SHA']
    assert sha(OUT/'grant.json')==os.environ['THERM_GRANT']==sha('grant.json')
    assert stage in JOBS
    for name in JOBS:
        if name==stage:break
        verify(OUT/(name+'.sha256'))
    health()
