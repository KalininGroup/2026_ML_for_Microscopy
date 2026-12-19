"""An alternative that estimates four directional offsets from a single detector read."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from scipy.spatial import cKDTree
def layout(x,neighbors,factor=.25,sym=False):
    # All detection rows are queried. No assignment or cell incidence is used.
    interior=((x>=64)&(x<576)).all(1)
    offsets=(x[neighbors[interior]]-x[interior,None,:]).reshape(-1,2)
    offsets=offsets[norm(offsets)>0]
    empty=np.full((len(x),4),-1,int)
    if not len(offsets):return empty,np.zeros((4,2)),0.
    theta=np.arctan2(offsets[:,1],offsets[:,0])
    moment=np.exp(4j*theta).mean()
    if abs(moment)<1.e-10:return empty,np.zeros((4,2)),float(abs(moment))
    phi=np.angle(moment)/4
    sector=np.floor((theta-phi)/(np.pi/2)+.5).astype(int)%4
    if len(set(sector))<4:return empty,np.zeros((4,2)),float(abs(moment))
    vectors=np.array([np.median(offsets[sector==k],axis=0)for k in range(4)])
    if sym:vectors=(vectors-np.roll(vectors,2,axis=0))/2
    d,rows=cKDTree(x).query(x[:,None,:]+vectors[None,:,:],k=2)
    ind=rows[:,:,0].copy()
    for i,k in zip(*np.where(d[:,:,0]==d[:,:,1])):
        ind[i,k]=np.argmin(norm(x-(x[i]+vectors[k])))
    reject=(np.diff(np.sort(ind,axis=1),axis=1)==0).any(1)
    reject|=(ind==np.arange(len(x))[:,None]).any(1)
    reject|=(d[:,:,0]>factor*norm(vectors)).any(1)
    ind[reject]=-1
    return ind,vectors,float(abs(moment))
