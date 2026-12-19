"""Use labels only after both detector queues are sealed. Shared pairs retain endpoint identity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from base import *
from sources import labels_ext,fields,old_labels,truth
from predict import sets,models,P,Q
import matching
def readpred(ds,tag):
 f=out/ds/(tag+'-predictions.npz')
 with np.load(f,allow_pickle=False) as dat:
  data={k:dat[k] for k in dat.files}
 c=data.pop('cuts');names=data.pop('names')
 for i,name in enumerate(names):
  yield str(name),{k:v[c[i]:c[i+1]]for k,v in data.items()}

def analyze(ds,A,B,p,y,ids,m,shift=0.):
 e=p['e']; link=p['link'];change=p['change'];pm=p['pm'];qm=p['qm']
 r,valid,miss,rp,sites=truth(ds,A,B,e,y,ids,m)
 agree=np.zeros(len(e),bool)
 good=valid&np.isfinite(change)
 agree[good]=(ids[rp[good],1]==link[good]).all(1)
 # Actual loss and errors refer to the labeled pair. Unverified or swapped links are never hits.
 derror=np.full(len(e),np.nan)
 if agree.any():
  lens=np.linalg.norm(y[rp[agree,0]]-y[rp[agree,1]],axis=1)
  lens=lens+shift
  rawerr=np.abs(p['length'][agree]-lens)
  newerr=np.abs(p['length'][agree]+change[agree]-lens)
  derror[agree]=newerr-rawerr
  signed=p['length'][agree]-lens
  direct=(np.abs(change[agree])>=.5)&(np.sign(change[agree])*signed>=(.5-np.abs(change[agree]))/2)
  assert np.all((direct==(derror[agree]>=.5))|(np.abs(derror[agree]-.5)<1e-10)|(np.abs(np.abs(change[agree])-.5)<1e-10))
  assert (np.abs(derror[agree])<=np.abs(change[agree])+1e-8).all()
 impossible=p['D']>4.
 # Rounded equalities very close to a geometric boundary are checked independently.
 assert not np.any((p['D']>4.+1e-10)&valid&~miss)
 eligible=np.abs(change)>=.5
 harmed=derror>=.5
 n=int((change<=-.5).sum())
 pool=int(eligible.sum())
 assert not np.any(harmed&~eligible&(np.abs(change)<.5-1e-10))
 harmed&=eligible
 r.update(linked=int(np.isfinite(change).sum()),agreements=int(agree.sum()),pool=pool,n=n,expanding=pool-n,
  harms=int(harmed.sum()),expanded_hits=int(((change>=.5)&harmed).sum()),all_linked_harm_025=int((derror>=.25).sum()),
  n_valid=int((agree&(change<=-.5)).sum()),n_invalid=int((~agree&(change<=-.5)).sum()),
  n_improved=int(((change<=-.5)&(derror<=-.5)).sum()),
  expected=n*harmed.sum()/pool if pool else 0.,p_ceiling=min(n,int(harmed.sum())),
  k=min(10,len(e)),q_ceiling=min(10,int(miss.sum())),
  impossible=int(impossible.sum()),certificate_applicable=int((valid&impossible).sum()),
  certificate_missed=int((~impossible&miss).sum()),collisions=int((impossible&(p['near']<=4)).sum()),
  collision_loss=int((impossible&(p['near']<=4)&miss).sum()))
 for bit,name in enumerate(P):
  mask=(pm&(1<<bit))!=0
  assert mask.sum()==n and (name=='rawshort' or not np.any(mask&~eligible))
  r[name]=int((mask&harmed).sum())
  r[name+'_valid']=int((mask&agree).sum())
 for bit,name in enumerate(Q):
  mask=(qm&(1<<bit))!=0
  assert mask.sum()==r['k']
  r[name]=int((mask&miss).sum());r[name+'_supported']=int((mask&valid).sum())
 return r,dict(agree=agree,valid=valid,sites=sites,miss=miss,derror=derror,ref=rp)

def match_again(A,B,y,t):
 ids=np.full((len(y),2),-1,dtype=np.int32)
 for j,a in enumerate((A,B)):
  pairs,_=matching.match(a[:,:2],y,t,force=True)
  ids[pairs[:,1],j]=pairs[:,0]
 return ids
def score(external):
 key=lock()
 for seal in ['predictions-seal.json']+(['external-seal.json'] if external else []):
  d=get(out/seal)
  assert d['lock']==key and len(d['results'])==(2 if seal.startswith('external')else 10)
  for rr in d['results']:assert sha(out/rr['file'])==rr['sha']
 if external:origin=get(out/'external/registration.json')['origin']
 start=stamp()
 main=[];rad=[]
 for ds in (['bfo'] if external else sets):
  for tag in models:
   matching.log.clear()
   if ds!='bfo':
    original=old_labels(ds,tag)
    specs=records(ds)
   extras=collections.defaultdict(list)
   for idx,((name,g,A,B),(name2,p)) in enumerate(zip(fields(ds,tag),readpred(ds,tag),strict=True)):
    assert name==name2
    if ds=='bfo':
     y,assign=labels_ext(name,A,B,origin)
     oldrow=None
     band='external'
    else:
     y,assign,oldrow=next(original)
     assert name==oldrow['image_id']
     if ds=='wei':
      scale=1000*float(specs[idx]['nm'])
      band='under8' if scale<8 else '8to15' if scale<=15 else 'over15'
     else:band=specs[idx]['noise']
    common=dict(dataset=ds,detector=tag,image=name,group=g,band=band)
    r,values=analyze(ds,A,B,p,y,assign,oldrow)
    main.append(dict(**common,**r))
    if ds in ('wei','experimental','blur','bfo'):
     for k,v in values.items():extras[k].append(v)
     for radius in (1.,3.):
      ids=match_again(A,B,y,radius)
      # D threshold in the geometric assertion scales with tolerance.
      extra=p.copy()
      extra['D']=extra['D']*2/radius
      extra['near']=extra['near']*2/radius
      rr,_=analyze(ds,A,B,extra,y,ids,None)
      rad.append(dict(**common,condition='r'+str(int(radius)),**rr))
     if ds in ('wei','bfo'):
      for shift in (-.25,.25):
       rr,_=analyze(ds,A,B,p,y,assign,oldrow,shift)
       rad.append(dict(**common,condition='label_length_'+str(shift),**rr))
     if ds=='bfo':
      for trial in (0.,.5,1.):
       alt,z=labels_ext(name,A,B,trial)
       rr,_=analyze(ds,A,B,p,alt,z,None)
       rad.append(dict(**common,condition='origin_'+str(trial),**rr))
   if extras:
    with (out/ds/(tag+'-labels.npz')).open('xb')as fp:np.savez_compressed(fp,**{k:np.concatenate(v) for k,v in extras.items()})
   print(stamp(),ds,tag,'scored',flush=True)
 label='external-' if external else ''
 table(out/(label+'fields.csv'),main)
 table(out/(label+'sensitivity.csv'),rad)
 put(out/(label+'scored.json'),dict(lock=key,start=start,finished=stamp(),rows=len(main),table=sha(out/(label+'fields.csv'))))
if __name__=='__main__':score('--external'in sys.argv)
