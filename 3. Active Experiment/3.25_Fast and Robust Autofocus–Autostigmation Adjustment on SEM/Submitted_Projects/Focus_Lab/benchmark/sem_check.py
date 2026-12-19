"""Descriptive audit of two completed runs. Only uses previously opened material."""
import sys,csv,math,itertools,json,hashlib
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median,mean
p=Path(__file__).resolve().parent
e=p/'evidence'
out=p/'checks'
out.mkdir(exist_ok=True)
def rows(q):
 with q.open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def emit(name,data):
 with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f, fieldnames=list(data[0]))
  w.writeheader();w.writerows(data)
def get(q):return json.loads(q.read_bytes())
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def mapping():
 return {x['path']:x['sha256'] for x in rows(e/'Inventory.csv')}
def sem():
 meta=mapping()
 base=e/'sem/results'
 fields=get(e/'sem/selection.json')['selected']
 moves=get(e/'sem/upstream/pretrained/plain47_64_64_32/deploy_meta.json')['moves']
 coords=lambda x:tuple(map(int,x.split()))
 def identity(t):return t['start'],int(t['limit']),t['policy']
 cross=[];diff=Counter();repeat=Counter()
 for field in sorted(fields):
  for b in ('episodes.csv','trajectory.csv'):
   f=base/field/b
   assert sha(f)==meta[f.relative_to(e).as_posix()]
  ends={identity(t):t for t in rows(base/field/'episodes.csv')}
  logs={}
  for k,tr in itertools.groupby(rows(base/field/'trajectory.csv'),key=identity):
   at=coords(k[0]);series=[];blocked=[];partial=[];override=[]
   for r in tr:
    after=coords(r['actual']);i=int(r['i']);a=r['action']
    if not r['reason']:
     axis,val=moves[a]
     moved=after['ZXY'.index(axis)]-at['ZXY'.index(axis)]
     if moved==0:blocked.append(i)
     elif moved!=val:partial.append(i)
    if a!=r['top']:override.append(i)
    series.append((a,after,r['reason']))
    at=after
   assert len(blocked)==int(ends[k]['blocked'])
   logs[k]=(series,blocked,partial,override)
   if k[2]=='both' and blocked:
    i=blocked[0]
    if i+1<len(series) and not series[i+1][2]:
     repeat[k[1],'opportunity']+=1
     repeat[k[1],'same_action']+=int(series[i][0]==series[i+1][0])
    else:repeat[k[1],'terminal']+=1
   if k[2]=='remember' and override:
    diff[k[1],'memory_overrides']+=1
    if not blocked or min(override)<min(blocked):diff[k[1],'pre_zero']+=1
  assert len(logs)==len(ends)==2744
  for start in sorted(set(q[0] for q in ends)):
   row={'field':field,'start':start}
   for lim in [3,4]:
    blocked=[bool(logs[start,lim,t][1]) for t in ('both','remember','retry','reverse')]
    assert len(set(blocked))==1
    row[f'block{lim}']=int(blocked[0])
    for key in ('correct','wrong','requests'):
     row[key+str(lim)]=int(ends[start,lim,'retry'][key])-int(ends[start,lim,'remember'][key])
    row['rev'+str(lim)]=int(ends[start,lim,'reverse']['correct'])-int(ends[start,lim,'retry']['correct'])
   row['gap']=row['correct3']-row['correct4']
   cross.append(row)
 emit('sem_starts',cross)
 grouped=[]
 for s,t in [(0,0),(1,0),(0,1),(1,1)]:
  subset=[x for x in cross if x['block3']==s and x['block4']==t]
  grouped.append(dict(narrow=s,full=t,n=len(subset),positive=sum(x['gap']>0 for x in subset),negative=sum(x['gap']<0 for x in subset),**{u:sum(x[u] for x in subset) for u in ['correct3','correct4','gap','rev3','rev4','wrong3','wrong4','requests3','requests4']}))
 assert sum(t['gap'] for t in grouped)==205
 emit('block_groups',grouped)
 return dict(paired=grouped,repeats={str(k):v for k,v in repeat.items()},overrides={str(k):v for k,v in diff.items()})
if __name__=='__main__':
 result=sem()
 (out/'sem_summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 print(result)
