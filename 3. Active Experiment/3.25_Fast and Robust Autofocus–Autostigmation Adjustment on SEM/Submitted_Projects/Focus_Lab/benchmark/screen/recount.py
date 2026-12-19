from pathlib import Path
import math,csv,sys,json,datetime,itertools,collections,statistics,hashlib
home=Path(__file__).parent.resolve()
res=Path(sys.argv[1]).resolve()
conf=json.loads((res/'started.json').read_text(encoding='utf8'))['configuration']
def readcsv(f):return list(csv.DictReader(f.read_text(encoding='utf8').splitlines()))
def output(f,items):
 with (res/f).open('x',encoding='utf-8',newline='') as h:
  w=csv.DictWriter(h,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
def pct(x):return 100*statistics.mean(x)
data=[];pairs=[];freq=collections.Counter()
for v in conf['volumes']:
 folder=res/v
 assert (folder/'complete.json').exists()
 d={}
 for c in conf['conditions']:
  for m in conf['methods']:
   stem=f'{c}-{m}'
   a=readcsv(folder/(stem+'.csv'));sc=json.loads((folder/(stem+'.json')).read_text())
   z=[json.loads(line) for line in (folder/(stem+'.jsonl')).read_text().splitlines()]
   n=len(a)
   assert n==len(z)==sc['n_episodes']==(conf['starts'] or 729)
   assert all(int(x['steps'])==len(t['path'])+1<=conf['cap'] for x,t in zip(a,z))
   starts=[tuple(int(x['start_i'+ax]) for ax in 'zxy') for x in a]
   if not d:base=starts
   assert base==starts and len(set(starts))==n
   assert all(tuple(x['start_offset'])==s for x,s in zip(z,starts))
   for x in a:
    is_target=all(int(x['final_i'+k])==0 for k in 'zxy')
    assert (x['outcome']=='success')==(int(x['success'])==1)==is_target if x['outcome'] in ('success','wrong_stop') else int(x['success'])==0
   if c=='open':assert not sc['blocks'] and not sc['forced']
   ok=[int(r['success']) for r in a]
   assert abs(statistics.mean(ok)-sc['exact_success'])<1e-10
   ds=[int(r['final_distance']) for r in a if r['success']=='0']
   d[c,m]=ok
   data.append(dict(volume=v,condition=c,method=m,n=n,correct=sum(ok),percent=pct(ok),wrong=sum(r['outcome']=='wrong_stop' for r in a),timeouts=sum(r['outcome']=='truncated' for r in a),left=sum(r['outcome']=='left_area' for r in a),steps=sum(int(r['steps']) for r in a),failure_distance_sum=sum(ds),b=sum(r['blocks'] for r in z),interventions=sum(r['forced'] for r in z),avg_steps=sc['mean_steps']))
 for s in base:freq['face' if max(map(abs,s))==4 else 'interior']+=1
 if 'open' in conf['conditions']:
  for m in ('reverse','retry'):
   if m in conf['methods']:
    assert (folder/'open-actor.csv').read_bytes()==(folder/f'open-{m}.csv').read_bytes()
 for g in ['all','face','interior']:
  idx=[i for i,s in enumerate(base) if g=='all' or (max(map(abs,s))==4)==(g=='face')]
  if not idx:continue
  def diff(c,l,r):return pct([d[c,l][i]-d[c,r][i] for i in idx])
  if {('open','gradient'),('clamp','gradient'),('clamp','reverse'),('clamp','retry'),('open','actor'),('clamp','actor')}<=set(d):
   pairs.append(dict(volume=v,starts=g,n=len(idx),actor_gradient_open=diff('open','actor','gradient'),actor_gradient_clamp=diff('clamp','actor','gradient'),interaction_pp=diff('open','actor','gradient')-diff('clamp','actor','gradient'),reverse_vs_retry_clamp_pp=diff('clamp','reverse','retry'),reverse_vs_actor_clamp_pp=diff('clamp','reverse','actor')))
output('by-volume.csv',data)
output('contrasts.csv',pairs)
agg=[]
for c,m in itertools.product(conf['conditions'],conf['methods']):
 sub=[r for r in data if r['method']==m and r['condition']==c];tot=lambda k:sum(r[k] for r in sub)
 n=tot('n');mis=n-tot('correct')
 assert mis==tot('wrong')+tot('timeouts')+tot('left')
 agg.append(dict(condition=c,method=m,n=n,correct=tot('correct'),macro_pct=statistics.mean(r['percent'] for r in sub),wrong=tot('wrong'),timeout=tot('timeouts'),left=tot('left'),average_steps=tot('steps')/n,mean_failure_distance=tot('failure_distance_sum')/mis if mis else 0,blocked=tot('b'),forced=tot('interventions')))
output('overall.csv',agg)
print('starts',dict(freq))
for r in agg:print(r['condition'],r['method'],r['correct'],round(r['macro_pct'],2),round(r['average_steps'],2))
print('paired',[(r['volume'],round(r['interaction_pp'],2)) for r in pairs if r['starts']=='all'])
