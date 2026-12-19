from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
root=Path('d14/unz/HRAFM-exp-images')
def features(f):
    a=np.asarray(Image.open(f).convert('L').resize((128,128)),float)
    b=gaussian_filter(a,2)-gaussian_filter(a,10)
    return b/np.linalg.norm(b)
groups={p.name:[features(f) for f in sorted(p.glob('*Freq*.png'))] for p in sorted(root.iterdir()) if p.is_dir()}
groups={k:v for k,v in groups.items() if len(v)>1}
def match(a,b):
    return max((a*np.rot90(b,r)).sum() for r in range(4))
hits=[]
for k,v in groups.items():
    refs={name:np.mean(xs[::2],axis=0) for name,xs in groups.items()}
    pred=[max(refs,key=lambda j:match(a,refs[j]/np.linalg.norm(refs[j]))) for a in v[1::2]]
    hits.extend(j==k for j in pred)
    print(k,'correct',pred.count(k),'queries',len(pred))
print('stack retrieval',sum(hits),'/',len(hits),'accuracy %.4f'%np.mean(hits))
