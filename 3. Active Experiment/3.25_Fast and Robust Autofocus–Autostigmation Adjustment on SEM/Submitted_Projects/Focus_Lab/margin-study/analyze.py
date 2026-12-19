"""Aggregate immutable per-start archives. Requires NumPy, no raw images."""
from pathlib import Path
import numpy as np,sys,json,hashlib,os,csv,itertools
from collections import Counter
wd=Path(__file__).resolve().parent
p=Path(os.environ.get('SEM_WORK',wd/'results'))
def write(name,rows):
 with (p/(name+'.csv')).open('w',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(name):
 with (p/name).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def recfile(v):
 f=p/'episodes'/(v+'.npz')
 with np.load(f)as q:return {k:q[k]for k in q.files}
def percent(n,k):return 100*n/k if k else None
def dims(b,m,rs):
 return [r for r in rs if r['cap']==b and r['arm']==m]
def analyze():
 rows=[];pairs=[];g=[];native=0
 gate=json.loads((p/'gate.json').read_bytes())
 assert gate['legacy_check']==[425,819,13,2560]
 assert hashlib.sha256((wd/'protocol.lock.json').read_bytes()).hexdigest()==gate['lock']
 for v in sorted(gate['cache']):
  z=recfile(v);day=str(z['date']);modes=z['arms'].tolist();caps=z['budgets'].tolist();st=z['starts'];x=z['results']
  n=len(st);h=int(st.max());codes=z['reasons'].tolist()
  assert z['columns'].tolist()==['end_z','end_x','end_y','cost','images','stop','margin_frames','moves','travel','largest','reversals','axis_cost','unique']
  assert x.shape==(7,28,n,13) and n==(2*h+1)**3 and len(np.unique(st,axis=0))==n
  g.append(dict(volume=v,date=day,n=n,donor_gap=int(z['incomplete']),shift=int(z['shift'])))
  for k,cap in enumerate(caps):
   hits={};edge={};confirmed={}
   for j,arm in enumerate(modes):
    r=x[k,j];end=np.abs(r[:,:3]);cost=r[:,3];stop=r[:,5]
    assert np.all(cost<=cap)and np.min(cost)>0
    exits=stop==codes.index('exit');timeout=stop==codes.index('truncated');legal=~(exits|timeout)
    hit=legal&(end.max(1)==0)
    wrong=legal&~hit
    assert (wrong|hit|exits|timeout).all()
    fixed=hit&(stop==codes.index('fixed'))
    guard=hit&(stop==codes.index('guard'))
    touched=(r[:,6]>0)|exits
    hits[arm]=hit;edge[arm]=touched;confirmed[arm]=fixed
    rule='query' if arm.endswith('_up')else 'axes' if arm.startswith('axis')else 'camera'
    rows.append(dict(volume=v,date=day,cap=cap,arm=arm,rule=rule,n=n,hits=hit.sum(),exact=100*hit.mean(),near=100*(legal&(end.max(1)<=1)).mean(),wrong=wrong.sum(),exits=exits.sum(),timeout=timeout.sum(),confirmed=fixed.sum(),guard=guard.sum(),mean_cost=cost.mean(),mean_images=r[:,4].mean(),mean_moves=r[:,7].mean(),mean_l1=r[:,8].mean(),peak_jump=r[:,9].max(),reversals=r[:,10].mean(),edge=touched.sum()if rule!='query'else ''))
   for hy,base in [('hybrid','search'),('hybrid','swap'),('hybrid','swap4'),('hybrid','random'),('hybrid','hill_cam'),('hybrid','sweep_cam'),('hybrid','probe'),('axisH','axis'),('old4H','old4'),('legacyH','legacy'),('multiH','multi'),('halfH','half'),('rawH','raw'),('blurH','blur')]:
    a=hits[hy];b=hits[base];both=a&b;gain=a&~b;harm=b&~a
    sub={'all':np.ones(n,bool)}
    if (hy,base)==('hybrid','search'):
     border=edge[hy]|edge[base];interior=np.max(abs(st),axis=1)<=h-2
     sub.update(unblocked=~border,exposed=border,interior=interior,outer=~interior)
    for name,q in sub.items():
     pairs.append(dict(volume=v,date=day,cap=cap,hy=hy,base=base,stratum=name,n=q.sum(),wins=gain[q].sum(),harms=harm[q].sum(),both=both[q].sum(),neither=(~(a|b))[q].sum(),delta=percent(gain[q].sum()-harm[q].sum(),q.sum()),sweep_delta=percent(confirmed[hy][q].sum()-confirmed[base][q].sum(),q.sum())))
  archive=json.loads((p/'native'/(day+'.json')).read_bytes())
  for r in archive:
   if r['volume']!=v:continue
   actual=x[caps.index(25),modes.index(r['arm']),r['index']].tolist()
   actual[5]=codes[actual[5]]
   assert r['row']==actual[:len(r['row'])]
   native+=1
 assert sum(i['n']for i in g)==25346 and native==720
 write('fields',rows);write('paired',pairs);write('mapping',g)
 dates=sorted({r['date']for r in rows})
 assert len(dates)==7
 totals=[];summary=[];date_rows=[]
 for cap in caps:
  for m in modes:
   f=dims(cap,m,rows)
   d=dict(cap=cap,arm=m,rule=f[0]['rule'])
   d.update({k:sum(r[k]for r in f)for k in ['n','hits','wrong','exits','timeout','confirmed','guard']})
   d.update({k:np.mean([r[k]for r in f])for k in ['exact','near','mean_cost','mean_images','mean_l1']})
   totals.append(d)
  for hy,base,st in sorted({(x['hy'],x['base'],x['stratum'])for x in pairs}):
   r=[i for i in pairs if (i['cap'],i['hy'],i['base'],i['stratum'])==(cap,hy,base,st) and i['n']]
   if not r:continue
   arr=[];leave=[]
   for dt in dates:
    dx=[i['delta']for i in r if i['date']==dt]
    if not dx:continue
    arr.append(float(np.mean(dx)))
    leave.append(np.mean([i['delta']for i in r if i['date']!=dt]))
    date_rows.append(dict(cap=cap,hy=hy,base=base,stratum=st,date=dt,n_vol=len(dx),diff=arr[-1],without_date=leave[-1]))
   a=np.array(arr)
   m=a.mean();valid=len(a)==7
   rad=2.446912*a.std(ddof=1)/np.sqrt(7) if valid else np.nan
   pv=sum(abs(a@z)>=abs(a.sum())-1.e-8 for z in itertools.product([-1,1],repeat=7))/128 if valid else np.nan
   summary.append(dict(cap=cap,hy=hy,base=base,stratum=st,volumes=len(r),n=sum(i['n']for i in r),wins=sum(i['wins']for i in r),harms=sum(i['harms']for i in r),vol_delta=np.mean([i['delta']for i in r]),sweep_delta=np.mean([i['sweep_delta']for i in r]),dates=len(arr),positive=int((a>1.e-8).sum()),equal_date=m,lower=m-rad,upper=m+rad,flip=pv,loo_min=min(leave),loo_max=max(leave)))
 write('totals',totals);write('deltas',summary);write('dates',date_rows)
 def get(cap,b):return next(r for r in summary if (r['cap'],r['hy'],r['base'],r['stratum'])==(cap,'hybrid',b,'all'))
 m=get(25,'search')
 gates={'five_points':bool(m['vol_delta']>=5),'six_dates':bool(m['positive']>=6),'leave_one_date':bool(m['loo_min']>0),'matched_swap':bool(get(25,'swap')['vol_delta']>=5),'multi_swap':bool(get(25,'swap4')['vol_delta']>=5)}
 gates['narrow']=all(gates.values())
 gates['practical']=bool(gates['narrow']and min(get(25,b)['vol_delta']for b in ['hill_cam','sweep_cam'])>0)
 target=next(r['exact'] for r in totals if r['arm']=='hybrid' and r['cap']==25)
 gates['first_search_cap']=next((r['cap']for r in totals if r['arm']=='search'and r['exact']>=target),None)
 gates['delta25minus50_pp']=float(m['vol_delta']-get(50,'search')['vol_delta'])
 gates['episodes']=sum(int(r['n'])for r in totals)
 gates['checked_native']=native
 print(gates)
 (p/'decision.json').write_text(json.dumps(gates,indent=2),encoding='utf-8')
if __name__=='__main__':analyze()
