"""What the tool says about images that are not lattice images. Added 17 December 2026, see RELEASE.md.
No threshold is fitted here and nothing is classified: this only records the behaviour the caveat describes.
Usage: python -E -B validity.py"""
import json
from pathlib import Path
import numpy as np
import tool118 as S
here=Path(__file__).resolve().parent;inp=here.parent/'identity'/'inputs'/'experimental'
with np.load(inp/'images.npz',allow_pickle=False) as v:im={k:v[k] for k in v.files}
frame=lambda i:im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float)
def row(x):
    r=S.decide(x);return dict(shape=list(x.shape),spacings=len(r['pairs']),counts=r['counts'],image_confidence=round(float(r['image_confidence']),3))
out={'frame 1 as recorded':row(frame(0)),'frame 1 contrast inverted':row(-frame(0))}
for seed in(118,119,120):out['Gaussian noise, seed %d'%seed]=row(np.random.default_rng(seed).normal(size=(256,256)))
out['constant image']=row(np.ones((64,64)))
for k,v in out.items():print('%-28s'%k,v['counts'],'confidence',v['image_confidence'])
(here/'validity.json').write_text(json.dumps(out,indent=1))
