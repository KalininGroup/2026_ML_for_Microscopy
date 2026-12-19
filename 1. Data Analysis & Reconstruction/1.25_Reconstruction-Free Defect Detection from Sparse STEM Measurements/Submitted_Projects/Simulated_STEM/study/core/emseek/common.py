"""Portable I/O and exact decision-equivalent calibration for the unchanged numerical scripts."""
from pathlib import Path
import os,sys,hashlib,time,json,csv,math

D=Path(__file__).resolve().parent
K=D.parent/'readers'
O=Path(os.environ.get('EM_REPLAY_OUT',str(D/'unused')))
IDS=tuple(range(87,108))
STRESSES=('clean','read_noise')
ARMS=('direct','completed')
UNITS={4:104858,6:157286,7:183501,8:209715,10:262144}
TAGS={4:'10',6:'15',7:'17.5',8:'20',10:'25'}
CAPS={'top1':1,'top10':10,'top40':40,'top150':150}
SET=D/'thresholds.json'
INVENTORY=D/'source-digests.txt'
def rules(k):return ('continuous','tuned','archived',*CAPS) if k==8 else ('continuous','archived',*CAPS)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def dump(p,x):
    with Path(p).open('x') as f:json.dump(x,f,sort_keys=True,indent=1,allow_nan=False)
def rows(p,x):
    with Path(p).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)
def verify(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():raise ValueError('Missing or linked manifest: '+p.name)
    for ln in p.read_text().splitlines():
        h,n=ln.split(None,1)
        file=p.parent/n
        if (not file.is_file() or file.is_symlink() or not file.resolve().is_relative_to(p.parent.resolve())
                or sha(file)!=h):raise ValueError('Missing or modified member: '+file.name)
def items():
    inv={int(i):(h,k) for i,h,k in (r.split() for r in INVENTORY.read_text().splitlines())}
    if tuple(inv)!=IDS:raise ValueError('Incomplete input roster')
    return inv
def pins():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    if not K.is_dir():raise ValueError('Keep the readers folder beside emseek')
    expected={K/'SHA256SUMS':'c396f586dc6bedb3bc491675b4d1dcb5ac4ede2dc5e5ae89fa60a459fa6f238e',
        SET:'9fd90790d4984c5d3a2d2fc309fb075240a6784f80e44a86ca77ccc537ed0c66',
        INVENTORY:'78ee3e841ab983594c9447b514920211eeb7be4ac97156bcfcb926aa447d0620',
        D/'predict.py':'6d8ff616f7681accc2b6c5d8dd8d2ab87b99039d76ca47a133f2c3d9dc0e4432',
        D/'grade.py':'5e50134673c16166de55a34c163812610d2c6303b242e924cad5f0a14dd6b485',
        D/'mask_check.py':'02171316b77fb7e6c2b45a028deceffd47b10d1fad2019f2537b96d4d5639594',
        D/'policy.py':'0241150eb20784fde420d28b479bce3f52e7f0c2ad0c222d8a7af8f26cb6d0c4'}
    for p,h in expected.items():
        if not p.is_file() or p.is_symlink() or sha(p)!=h:raise ValueError('Unrecognized source: '+p.name)
    verify(K/'SHA256SUMS');verify(D/'SHA256SUMS')
    items()
def knot(rank,gate):
    # Maximal tolerated upper-tail count in the exact original double-precision comparison.
    lo,hi=-1,19201
    while hi-lo>1:
        m=(lo+hi)//2
        if 128.*rank/(1.+m)>gate:lo=m
        else:hi=m
    return 'never' if lo<0 else ('always' if lo==19200 else 19199-lo)
def expand(profile):
    v=profile['gate'];cut=profile['minimum']
    assert len(cut)==150 and math.isfinite(v) and v>0
    active={}
    for rank,value in enumerate(cut,1):
        idx=knot(rank,v)
        if isinstance(idx,int):
            assert math.isfinite(value)
            assert active.setdefault(idx,value)==value
        else:assert idx==value
    supports=sorted(active)
    assert supports
    table=[active[supports[0]]]*19200
    for j,i in enumerate(supports):
        end=supports[j+1] if j+1<len(supports) else 19200
        table[i:end]=[active[i]]*(end-i)
    assert all(a<=b for a,b in zip(table,table[1:]))
    return dict(gate=v,table=table)
def pin_params():
    x=read(SET)
    assert set(x)=={str(k) for k in UNITS}
    for k,q in x.items():
        assert set(q)==set(ARMS)
        for arm,p in q.items():
            p['continuous']=expand(p['continuous'])
            if k=='8':assert p['tuned']['trigger']==3
    return x
def member(i,label=False):
    if i not in IDS:raise ValueError('Unexpected field ID')
    if label:
        if os.environ.get('EM_REPLAY_STAGE')!='grade':raise ValueError('References unavailable before prediction closure')
        if sha(O/'predictions.sha256')!=os.environ['EM_REPLAY_PIN']:raise ValueError('Changed inference manifest')
        verify(O/'predictions.sha256')
    root=Path(os.environ['EM_REPLAY_BOXES' if label else 'EM_REPLAY_IMAGES'])
    f=root/(str(i)+('.txt' if label else '.png'))
    if (f.is_symlink() or not f.is_file() or not 0<f.stat().st_size<=8000000 or
            sha(f)!=items()[i][int(label)]):raise ValueError('Missing or changed public input: '+f.name)
    return f
def seal(name,files):
    with (O/(name+'.sha256')).open('x') as f:
        for item in files:print(sha(O/item),item,sep='  ',file=f)
def guard():
    if not O.is_dir() or O.is_symlink():raise ValueError('Output directory changed')
def start():
    if __name__!='common' or not os.environ.get('EM_REPLAY_STAGE'):raise ValueError('Start via replay.py')
    pins();guard()
