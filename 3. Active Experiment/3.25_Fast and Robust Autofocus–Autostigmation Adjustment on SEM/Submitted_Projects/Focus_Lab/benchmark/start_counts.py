"""Direct reconstruction by initial position. No controller code or simulated positions used."""
from pathlib import Path
import math,csv,json
from collections import Counter
p=Path(__file__).resolve().parent
def read(f):
 with f.open(newline='',encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def build():
 runs=p/'evidence/sem/results'
 previous=read(p/'checks/shell.csv')
 cases={}
 for f in sorted(runs.glob('vol_*/episodes.csv')):
  for t in read(f):
   coord=tuple(int(k) for k in t['start'].split())
   key=(t['volume'],coord)
   d=cases.setdefault(key,{})
   arm=(int(t['limit']),t['policy'])
   assert arm not in d
   d[arm]=dict(ok=int(t['reason']=='agent_stop' and t['final']=='0 0 0'),wrong=int(t['reason']=='agent_stop' and t['final']!='0 0 0'),timeout=int(t['reason']=='max_steps'),requests=int(t['requests']),block=int(int(t['blocked'])>0))
   assert d[arm]['ok']+d[arm]['wrong']+d[arm]['timeout']==1
 assert len(cases)==2744 and all(len(d)==8 for d in cases.values())
 summary={}
 for v in ['all']+sorted(set(f for f,k in cases)):
  summary[v]={}
  for label in ('inside','shell'):
   batch=[d for (f,k),d in cases.items() if (v=='all' or v==f) and (max(map(abs,k))==3)==(label=='shell')]
   total=len(batch)
   assert total==(8 if v=='all' else 1)*(218 if label=='shell' else 125)
   s={'n':total}
   for lim in (3,4):
    for pol in ['both','remember','retry','reverse']:
     s[str(lim)+pol]={k:sum(d[lim,pol][k] for d in batch) for k in ('ok','wrong','timeout','requests','block')}
    s[str(lim)+'discordant']=sum(d[lim,'retry']['ok']!=d[lim,'remember']['ok'] for d in batch)
   z=next(r for r in previous if r['field']==v and r['start']==label)
   assert all(int(z['correct'+str(lim)])==s[str(lim)+'retry']['ok']-s[str(lim)+'remember']['ok'] for lim in (3,4))
   summary[v][label]=s
 assert all(summary['all']['inside'][str(lim)+'discordant']==0 for lim in [3,4])
 (p/'checks/starting_counts.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 print(summary['all'])
 if (p/'range.template').exists():
  text=(p/'range.template').read_text(encoding='utf8').replace('@@DATA@@',json.dumps(summary,separators=(',',':')))
  (p/'Starting positions.html').write_bytes(text.encode())
if __name__=='__main__':build()
