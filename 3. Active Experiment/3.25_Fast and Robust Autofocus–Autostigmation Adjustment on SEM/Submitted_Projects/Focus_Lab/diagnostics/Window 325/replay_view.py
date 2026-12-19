"""Embed unaltered recorded PNGs and audited physical paths in one offline page."""
from pathlib import Path
import ast,base64,csv,hashlib,os,json,re
p=Path(__file__).resolve().parent
raw=Path(os.environ['SEM_DATA'])/'vol_01'
files={tuple(map(int,re.findall(r'[+-]?\d+',f.name))):f for f in raw.glob('img_Z*_X*_Y*.png')}
axes=[sorted({k[j]for k in files})for j in range(3)]
assert all(len(a)==7 and a[3]==0 for a in axes)
def image(q):
    f=files[tuple(a[t+3]for a,t in zip(axes,q))]
    return 'data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode('ascii')
with (p/'results/raw_paths.csv').open(encoding='utf8')as f:rows=list(csv.DictReader(f))
frames={}
runs=[]
for side,arm,label in [('0','learn','Hybrid · full grid'),('1','learn','Hybrid · restricted'),('1','tuned','Search · restricted'),('1','safeH','Hybrid · limits known'),('1','safeTuned','Search · limits known')]:
    record,=[x for x in rows if [x[z]for z in ('kind','v','window','side','arm')]==['wall','vol_01','2',side,arm]]
    q=ast.literal_eval(record['physical_start'])
    path=[tuple(x+y for x,y in zip(q,rel))for rel in json.loads(record['path_relative_to_start'])]
    assert q==(-1,0,2)
    result=ast.literal_eval(record['result'])
    assert tuple(path[-1])==result[:3]
    for j,pos in enumerate(path):
        if j==len(path)-1 and result[-1]==2:continue
        if side=='1':assert pos[1]<=1
        key=','.join(map(str,pos))
        if key not in frames:frames[key]=image(pos)
    runs.append(dict(label=label,path=path,code=result[-1],status='Exit' if result[-1]==2 else 'Exact stop' if result[:3]==(0,0,0)else 'Wrong stop',xmax=1 if side=='1' else 3))
assert runs[1]['path']==runs[0]['path'][:7]and runs[1]['code']==2
html=(p/'view.in').read_text(encoding='utf8').replace('__RECORDS__',json.dumps(runs)).replace('__IMAGES__',json.dumps(frames))
(p/'Replay.html').write_text(html,encoding='utf8')
print(len(frames),'recorded PNGs',[(r['label'],len(r['path']),r['status']) for r in runs])
