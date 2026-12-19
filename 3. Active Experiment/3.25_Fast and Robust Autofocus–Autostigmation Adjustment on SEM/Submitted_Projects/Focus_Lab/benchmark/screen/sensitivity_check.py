from pathlib import Path
import json,csv,hashlib
from collections import Counter
p=Path(__file__).parent
def read(f):return f.read_text(encoding='utf8')
def js(f):return json.loads(read(f))
def records(f):return list(csv.DictReader(read(f).splitlines()))
cfg=js(p/'Pilot.json')
base=p/'pilot-run'
sens=p/'sensitivity'
moves={int(k):tuple(step if i=='ZXY'.index(axis) else 0 for i in range(3)) for k,(axis,step) in js(p/'evidence/upstream/pretrained/plain47_64_64_32/deploy_meta.json')['moves'].items()}
assert js(sens/'note.json')['script']==hashlib.sha256((p/'sensitivity.py').read_bytes()).hexdigest()
raw={}
for mode in ('open','clamp'):
 t=Counter();improved=0;counts=[]
 for vol in cfg['volumes']:
  file=sens/vol/f'{mode}-gradient'
  vals=records(file.with_suffix('.csv'))
  ref=records(base/vol/f'{mode}-actor.csv')
  previous=records(base/vol/f'{mode}-gradient.csv')
  log=[json.loads(line) for line in read(file.with_suffix('.jsonl')).splitlines()]
  assert len(vals)==len(ref)==len(log)==len(previous)==64
  for x,y,z in zip(vals,ref,log):
    st=tuple(int(x['start_i'+ax]) for ax in 'zxy')
    assert st==tuple(int(y['start_i'+ax]) for ax in 'zxy')==tuple(z['start_offset'])
    pos=st
    for _,act,change,_ in z['path']:
      dest=tuple(i+j for i,j in zip(pos,moves[act]))
      if mode=='clamp':dest=tuple(min(4,max(-4,v)) for v in dest)
      assert tuple(change)==tuple(i-j for i,j in zip(dest,pos))
      pos=dest
    assert tuple(z['final_offset'])==pos==tuple(int(x['final_i'+ax]) for ax in 'zxy')
    assert len(z['path'])+1==int(x['steps'])<=46
    assert bool(int(x['success']))==(x['outcome']=='success')==(not any(pos))
    t[x['outcome']]+=1
    t['steps']+=int(x['steps'])
    t['trials']+=1
  ns=sum(int(x['success']) for x in vals)
  prev=sum(int(x['success']) for x in previous)
  actor=sum(int(x['success']) for x in ref)
  counts.append(dict(volume=vol,classic=ns,initial=prev,actor=actor))
  improved+=int(ns>prev)
 raw[mode]=dict(episodes=t['trials'],success=t['success'],wrong=t['wrong_stop'],exit=t['left_area'],timeout=t['truncated'],mean=t['steps']/t['trials'],improved=improved,comparison=counts)
 print(mode,raw[mode])
(p/'sensitivity-results.json').write_text(json.dumps(raw,indent=2),encoding='utf8')