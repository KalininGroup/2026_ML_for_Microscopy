"""Write the clean targets of the ParticleLocSeg training file next to the image array of method-118. Needs pandas for the pinned loader.
Usage: python -I -B export.py <path to dataset.pkl>   (METHOD118 names the folder; default ../method-118/data)"""
import sys,os,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent
sys.path[:0]=[str(root/'benchmark'/'evidence'/'atoms'/'upstream')]
from atoms_challenge.restricted_pickle import load
from atoms_challenge.sources import SOURCES
src=Path(sys.argv[1]);assert src.stat().st_size==SOURCES['training']['bytes']
out=Path(os.environ.get('METHOD118',root/'method-118'/'data'))
with src.open('rb') as f:d=load(f,allow_pandas=True)
g=np.stack([np.asarray(x,np.float32) for x in d['gaussian_ground_truths']]);x=np.stack([np.asarray(x,np.float32) for x in d['images']])
print(g.shape,g.dtype,float(g.min()),float(g.max()),x.shape,float(x.min()),float(x.max()))
np.save(out/'targets32.npy',g);np.save(out/'images32.npy',x)
for n in('targets32.npy','images32.npy'):print(n,hashlib.sha256((out/n).read_bytes()).hexdigest())
