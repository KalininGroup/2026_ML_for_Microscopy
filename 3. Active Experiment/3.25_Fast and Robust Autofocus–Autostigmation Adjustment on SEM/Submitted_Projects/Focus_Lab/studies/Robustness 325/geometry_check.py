"""Independent fixed-point check of the discrete graph proof and a local counterexample."""
from study import *
import pandas as pd
def reachable(volume,step):
    c=len(volume)//2
    active=np.zeros(volume.shape,bool);active[c,c,c]=True
    old=None;iters=0
    while not np.array_equal(old,active):
        old=active.copy()
        for d in range(1,step+1):
            for axis in range(3):
                front=tuple(slice(None,-d) if k==axis else slice(None)for k in range(3))
                back=tuple(slice(d,None) if k==axis else slice(None)for k in range(3))
                active[back]|=old[front]&(volume[front]>volume[back])
                active[front]|=old[back]&(volume[back]>volume[front])
        iters+=1
        if iters==24:at25=active.copy()
    return active,active if iters<24 else at25
def main():
    a=pd.read_csv(D/'geometry.csv').set_index(['v','score'])
    q=pd.read_csv(D/'extended.csv').set_index(['v','score','step'])
    for v in VOLS:
        img=read(v)
        for key,j in [('weak',17),('total',0),('fft',18)]:
            for d,tag in [(1,'one'),(2,'two')]:
                x,y=reachable(img[2:-2,2:-2,2:-2,j],d)
                assert abs(a.loc[(v,key),tag]-x.mean())<1.e-9
                assert abs(a.loc[(v,key),tag+'25']-y.mean())<1.e-9
                z,_=reachable(img[:,:,:,j],d)
                assert abs(q.loc[(v,key,d),'rate']-z[2:-2,2:-2,2:-2].mean())<1.e-9
    # Same readings at the pivot and all immediate axial neighbours. Opposite hidden global optima.
    L=np.zeros((5,5,5));L[2,2,2]=1;R=L.copy()
    L[0,2,2]=2;R[4,2,2]=2
    assert np.array_equal(L[1:4,1:4,1:4],R[1:4,1:4,1:4])and np.argmax(L)!=np.argmax(R)
    print('PASS 480 graph cases, local ambiguity example')
if __name__=='__main__':main()

