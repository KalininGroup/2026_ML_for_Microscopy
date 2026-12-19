"""Score 170 released frames from their sixteen raw patches each."""
from pathlib import Path
import hashlib,json
import numpy as np
from mlm3 import hrtem_desc as hd,hrtem_nxs as nx
import solution,fixed
R=Path(__file__).resolve().parent
def replay(frame,sample):
    d=None
    raw=sorted((R/'data'/sample).glob(frame+'_p*.nxs'))
    assert len(raw)==16
    img=np.empty((1024,1024),np.float32);ref=img.copy()
    maps={n:np.empty_like(img,dtype=t) for n,t in [('cls','u1'),('instance','i4'),('thickness_nm','f4')]}
    grid=set();secs=[]
    for path in raw:
        b=nx.read_patch(path);p=b['patch'];i,j=p['i0'],p['j0']
        assert frame==p['frame_id'] and (i,j) not in grid and int(p['size'])==256
        grid.add((i,j));sl=np.s_[i:i+256,j:j+256]
        img[sl]=b['meso_image'];ref[sl]=b['atomic'];secs.append(b['timing']['multislice_s'])
        for k in maps:maps[k][sl]=b['maps'][k]
        current=dict(sample=b['sample'],spec=b['spec'],optics=b['frame_optics'],frame=b['frame'])
        if d is None:d=current
        else:assert current==d
    assert grid=={(i,j) for i in range(0,1024,256) for j in range(0,1024,256)}
    d.update(meso_image=img,maps=maps)
    # All selected predictors use only these description fields. Mask maps are native integers.
    return sample, [float(hd.score_frame(fn(d), ref, d)['score'])
                    for fn in (fixed.generate, solution.generate)]

if __name__ == '__main__':
    from collections import defaultdict
    for name,digest in [('weights-all.pt','0177e3c7f64a23d91d7491eb829a505b97e636454f222e572dcc3e3280b97506'),
                        ('weights-1600.pt','3a0882b4e90b680c86e11b9a9b56d954d77ca0443360a70e0c360e223ee4fe52')]:
        if hashlib.sha256((R/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Checkpoint mismatch for {name}')
    roster=json.loads((R/'frames.json').read_text())
    scores=defaultdict(list)
    for frame, sample in roster.items():
        name, values=replay(frame,sample)
        scores[name].append(values)
    if len(scores)!=17 or any(len(v)!=10 for v in scores.values()):
        raise ValueError('Incomplete roster')
    means=np.stack([np.mean(v,axis=0) for v in scores.values()])
    result=np.maximum(means,0).mean(axis=0)
    print('Fixed, selected:', result)
    np.testing.assert_allclose(result,[0.33082,0.39803],rtol=0,atol=1e-5)
