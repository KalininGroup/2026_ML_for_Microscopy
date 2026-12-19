"""Copy unaltered V1.0 vol_01 PNGs into a reproducible offline pack."""
from pathlib import Path
import numpy as np
import os,sys,hashlib,zipfile,io,json,re
from PIL import Image
P=Path(__file__).resolve().parent
repo=P.parent
raw=Path(os.environ['SEM_DATA'])/'vol_01'
images={tuple(map(int,re.findall(r'[+-]?\d+',f.name))):f for f in raw.glob('img_Z*_X*_Y*.png')}
axes=[sorted({k[j]for k in images})for j in range(3)]
assert all(len(a)==7 and a[3]==0 for a in axes)
def entry(q):return '_'.join(map(str,q))+'.png'
with np.load(repo/'control-study/features/vol_01.npz') as data:
    expected={tuple(u):k.decode() for u,k in zip(data['xyz'],data['keys'])}
out=Path(sys.argv[1])
with zipfile.ZipFile(out,'x') as pack:
    for q in sorted(expected):
        path=images[tuple(a[t+3]for a,t in zip(axes,q))]
        payload=path.read_bytes()
        im=np.asarray(Image.open(io.BytesIO(payload)).convert('L'))
        assert hashlib.sha256(im.tobytes()).hexdigest()==expected[q]
        pack.writestr(zipfile.ZipInfo(entry(q)),payload)
print(len(expected),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
