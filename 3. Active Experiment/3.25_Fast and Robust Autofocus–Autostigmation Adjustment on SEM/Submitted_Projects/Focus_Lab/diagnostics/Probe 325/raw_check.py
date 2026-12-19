"""Read the actual image pairs by the dataset's index CSV, bypassing both feature caches.
Post-lock independent code path, using the same optics and training algorithm."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from learn import train,pair
import gzip
from concurrent.futures import ProcessPoolExecutor
def one(d):
    te=[v for v in views if day[v]==d]
    trainset=sorted(set(views)-set(te))
    reg=train(trainset);reg.n_jobs=1
    total=0
    for v in te:
        folder=inputs/v
        refs={tuple(int(a[k]) for k in ('iz','ix','iy')):a['filename'] for a in csvin(raw/v/'dataset_labels.csv')}
        h=max(abs(q[0]) for q in refs)
        assert h==width(v)//2 and len(refs)==width(v)**3
        def pixel(q):
            return cv2.imdecode(np.fromfile(raw/v/refs[q],dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        with gzip.open(results/(v+'-first.csv.gz'),'rt')as f:
            saved={(int(a['index']),int(a['draw'])):a for a in csv.DictReader(f)}
        inner=synth.GridFit.from_npz(folder/'inner.npz')
        assert inner.exclude_outer
        renderer=synth.GridSynth(synth.GridImages(raw,v),inner,fit_inner=inner)
        X=[];labels=[]
        for i,(z,x,y) in enumerate(start_list(v)):
            z0=1 if z>0 else -1
            q=(z+z0,x,y)
            raw_in=pixel((z-z0,x,y))
            raw_out=pixel(q)
            fake,info=renderer.heldout_frame(q,draw=0)
            assert info['source']==[z,x,y]
            assert np.array_equal(pixel((z,x,y)),renderer.images.image((z,x,y)))
            in_feat=image_features(raw_in)
            for draw,out in [(-1,raw_out),(0,fake)]:
                out_feat=image_features(out)
                X.append(pair(in_feat,out_feat) if z0==1 else pair(out_feat,in_feat))
                r=saved[i,draw]
                assert (z,x,y)==tuple(int(r[c])for c in 'zxy')
                labels.append([int(r['j'+a]) for a in 'zxy'])
        preds=reg.predict(np.array(X))
        commands=np.rint(-preds).clip(-3,3).astype(int)
        assert np.array_equal(commands,labels),v
        total+=len(X)
    return d,total
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:ans=list(pool.map(one,days))
    assert sum(n for d,n in ans)==6848
    print('6,848 primary commands match direct labels, original images and re-rendered outward probes.',ans)

