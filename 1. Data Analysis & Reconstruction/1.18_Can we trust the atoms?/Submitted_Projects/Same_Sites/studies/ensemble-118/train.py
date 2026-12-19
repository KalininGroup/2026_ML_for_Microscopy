"""Train one ensemble. Usage: python -E -B train.py synthetic|blindspot   (GPU; METHOD118 for synthetic, ZHANG118 for blindspot)
Writes weights-<kind>.pt (a list of state dicts) and train-<kind>.log. Fixed: 5 members, seeds 118001..118005, step counts below."""
import sys,os,time,hashlib,json
from pathlib import Path
import numpy as np,torch
import ens118 as E
kind=sys.argv[1];STEPS=dict(synthetic=4000,blindspot=3000)[kind];here=E.HERE;lines=[]
def log(s):
    lines.append(s);print(s,flush=True)
if kind=='synthetic':
    d=Path(os.environ.get('METHOD118',E.ROOT/'method-118'/'data'));X=np.load(d/'images32.npy');Y=np.load(d/'targets32.npy')
    X=np.stack([E.scale(x) for x in X]);Y=(Y*np.sqrt(2*np.pi)).astype(np.float32);data=(X,Y);log('synthetic: %d scenes'%len(X))
else:
    get=E.R.frames();ks=list(E.DEV_FRAMES);assert min(ks)==25 and max(ks)==74,'only Zhang blocks 1 and 2 may be used for training'
    data=[E.scale(get(k)) for k in ks];log('blindspot: Zhang frames %d to %d'%(ks[0],ks[-1]))
t=time.time();S=[E.train(kind,data,118001+m,STEPS,log) for m in range(E.MEMBERS)]
torch.save(S,here/('weights-%s.pt'%kind));log('trained %d members in %.0f s on %s, torch %s'%(E.MEMBERS,time.time()-t,torch.cuda.get_device_name(0),torch.__version__))
log('sha256 '+hashlib.sha256((here/('weights-%s.pt'%kind)).read_bytes()).hexdigest());(here/('train-%s.log'%kind)).write_text('\n'.join(lines)+'\n')
