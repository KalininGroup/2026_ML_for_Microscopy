"""Reused acquired voxels only. No synthetic extension or classifier training."""
from shared import *
from concurrent.futures import ProcessPoolExecutor
def job(v):
    gi=grid(v);a=read(v);m=len(a)//2;h=m-2
    assert gi.half==[h]*3
    r=[]
    for z,x,y in gi.offsets():
        img=gi.image((z,x,y))
        assert img.shape==(388,388) and img.dtype==np.uint8
        weak,tr,strong=energies(img)
        old=a[z+m,x+m,y+m]
        assert abs(weak-old[17])<1.1e-5
        r.append(dict(volume=v,date=DATES[v],z=z,x=x,y=y,radius=max(abs(x),abs(y)),weak=weak,trace=tr,strong=strong,multi=old[0]))
    assert len(r)==(2*h+1)**3
    return r
if __name__=='__main__':
    validate()
    with ProcessPoolExecutor(4)as pool: rows=[r for g in pool.map(job,VOLS) for r in g]
    assert len(rows)==25346
    save('frames.csv',rows)
    print('Recorded only',len(rows))

