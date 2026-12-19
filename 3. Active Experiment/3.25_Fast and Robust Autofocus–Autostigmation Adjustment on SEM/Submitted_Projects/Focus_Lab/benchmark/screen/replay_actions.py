"""Independent accounting from serialized actions. No policy, simulator or image decoding."""
import json, csv, hashlib,statistics,collections
from pathlib import Path
p=Path(__file__).parent
def read(f):return f.read_text(encoding='utf-8')
def js(f):return json.loads(read(f))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):return list(csv.DictReader(read(f).splitlines()))
h=p/'pilot-run'
cfg=js(p/'Pilot.json')
for k,v in js(p/'Pilot-lock.json')['sha'].items():
 if k=='Plan-Codex.md':continue  # Private planning note is not distributed. Original digest retained.
 assert sha(p/k)==v,k
assert sha(p/'screen.py')==js(h/'started.json')['sha256']
moves={int(k):tuple(step if i=='ZXY'.index(axis) else 0 for i in range(3)) for k,(axis,step) in js(p/'evidence/upstream/pretrained/plain47_64_64_32/deploy_meta.json')['moves'].items()}
out=[];groups=collections.defaultdict(dict)
n=0;steps=0;matches=0
for v in cfg['volumes']:
 for c in cfg['conditions']:
  for m in cfg['methods']:
   z=[json.loads(line) for line in read(h/v/(c+'-'+m+'.jsonl')).splitlines()]
   t=rows(h/v/(c+'-'+m+'.csv'))
   assert len(z)==len(t)==cfg['starts']
   for r,k in zip(z,t):
    xyz=tuple(r['start_offset']);orig=xyz
    assert xyz==tuple(int(k['start_i'+ax]) for ax in 'zxy')
    forced=None
    for proposal,action,delta,was_forced in r['path']:
     step=moves[action]
     assert bool(was_forced)==(forced is not None)
     if was_forced:assert step==forced
     else:assert proposal==action
     is_retry=forced is not None and m=='retry' and step==last_move
     forced=None
     dest=tuple(i+j for i,j in zip(xyz,step))
     if c=='clamp':dest=tuple(min(4,max(-4,x)) for x in dest)
     assert tuple(delta)==tuple(i-j for i,j in zip(dest,xyz))
     if dest==xyz and m in ('reverse','retry'):
      if m=='retry' and not is_retry:forced=step
      else:forced=tuple(int(x<0)-int(x>0) for x in step)
     xyz=dest;last_move=step
    assert tuple(r['final_offset'])==xyz==tuple(int(k['final_i'+ax]) for ax in 'zxy')
    assert sum(map(abs,xyz))==int(k['final_distance'])
    assert r['outcome']==k['outcome']
    stop=k['outcome']=='success'
    assert stop==bool(int(k['success']))==(not any(xyz) and k['outcome'] in ('success','wrong_stop'))
    assert len(r['path'])+1==int(k['steps'])<=50
    assert (c,m) not in groups[v,orig]
    groups[v,orig][c,m]=r
    n+=1;steps+=len(r['path'])
assert len(groups)==512 and all(len(v)==8 for v in groups.values())
for d in groups.values():
 for m in ('reverse','retry'):
  assert d['open','actor']['path']==d['open',m]['path']
  matches+=1
summary={'n_episodes':n,'movement_records':steps,'open_episode_path_checks':matches,'distinct_lattice_coordinates':len(set(k for v,k in groups)),'field_start_pairs':len(groups)}
for g in ['all','face','interior']:
 subset=[z for (v,k),z in groups.items() if g=='all' or (max(map(abs,k))==4)==(g=='face')]
 dd={'n':len(subset)}
 for c in cfg['conditions']:
  for m in cfg['methods']:dd[c+'_'+m]=sum(int(z[c,m]['success']) for z in subset)
 dd['reverse_gain_pp']=100*(dd['clamp_reverse']-dd['clamp_actor'])/dd['n']
 dd['guard_vs_retry_pp']=100*(dd['clamp_reverse']-dd['clamp_retry'])/dd['n']
 dd['contrast_pp']=100*((dd['open_actor']-dd['open_gradient'])-(dd['clamp_actor']-dd['clamp_gradient']))/dd['n']
 summary[g]=dd
summary['episode_file_hashes']={str(f.relative_to(h)):sha(f) for f in h.glob('vol_*/*.jsonl')}
(p/'Audit-pilot.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
del summary['episode_file_hashes'];print(summary)