"""Replace members that failed to train. A member fails if its final training loss is more than ten times the median of the five. The rule reads the
training log only. A failed member is retrained with the next unused seed. Usage: python -E -B repair.py synthetic   (GPU, METHOD118)"""
import sys,os,re,hashlib,shutil
from pathlib import Path
import numpy as np,torch
import ens118 as E
kind=sys.argv[1];assert kind=='synthetic';here=E.HERE;log=(here/('train-%s.log'%kind)).read_text().splitlines();STEPS=4000
last={int(m.group(1)):float(m.group(2)) for l in log for m in [re.match(r'%s seed (\d+) step %d loss ([0-9.]+)'%(kind,STEPS-1),l)] if m}
seeds=sorted(last);med=float(np.median([last[s] for s in seeds]));bad=[s for s in seeds if last[s]>10*med];print('final losses',last,'median',med,'failed',bad)
if bad:
    shutil.copy(here/('weights-%s.pt'%kind),here/('weights-%s.first.pt'%kind));S=torch.load(here/('weights-%s.pt'%kind),map_location='cpu',weights_only=True)
    d=Path(os.environ.get('METHOD118',E.ROOT/'method-118'/'data'));X=np.stack([E.scale(x) for x in np.load(d/'images32.npy')]);Y=(np.load(d/'targets32.npy')*np.sqrt(2*np.pi)).astype(np.float32)
    out=[];nxt=max(seeds)+1
    def say(s):
        out.append(s);print(s,flush=True)
    for s in bad:
        while True:
            st=E.train(kind,(X,Y),nxt,STEPS,say);f=float(re.search(r'loss ([0-9.]+)$',out[-1]).group(1));say('seed %d replaces seed %d: final loss %.5f'%(nxt,s,f));nxt+=1
            if f<=10*med:break
        S[seeds.index(s)]=st
    torch.save(S,here/('weights-%s.pt'%kind));say('sha256 '+hashlib.sha256((here/('weights-%s.pt'%kind)).read_bytes()).hexdigest())
    with open(here/('train-%s.log'%kind),'a') as f:f.write('repair: final losses %s, median %.5f, failed %s\n'%(last,med,bad)+'\n'.join(out)+'\n')
