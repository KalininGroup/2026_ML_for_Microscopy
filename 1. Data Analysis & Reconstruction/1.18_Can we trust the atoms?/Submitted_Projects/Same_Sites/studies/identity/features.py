"""Only detector coordinates, readout confidence, dimensions and the raw image enter this module."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
def nn(x):
 if len(x)<2:return np.ones(len(x))
 return cKDTree(x).query(x,k=2)[0][:,1]
def sample(x,p):
 return map_coordinates(x,[p[...,1],p[...,0]],order=1,mode='nearest',prefilter=False)
def raw_features(x,p):
 # p is n pairs x 2 endpoint coordinates x 2 axes (column,row).
 d=np.linalg.norm(p[:,0]-p[:,1],axis=1)
 r=np.clip(.37*d,1.5,6)
 theta=np.arange(12)*np.pi/6.
 axes=np.stack((np.cos(theta),np.sin(theta)),axis=-1)
 radius=r[:,None,None,None]*axes[None,None]
 circle=sample(x,p[:,:,None]+radius)
 core=sample(x,p[:,:,None]+.30*radius)
 mid=sample(x,p.mean(1))
 centre=sample(x,p)
 mu=(centre+core.mean(2))*.5
 spread=np.maximum(.00001,np.std(np.concatenate([circle,core],axis=2),axis=2))
 prominence=(mu-np.median(circle,axis=2))/spread
 asymmetry=np.linalg.norm((circle@axes)/6,axis=-1)/spread
 saddle=(mu.min(1)-mid)/spread.mean(1)
 return np.column_stack((prominence.min(1),prominence.mean(1),asymmetry.max(1),asymmetry.mean(1),saddle,mu.min(1),np.abs(mu[:,1]-mu[:,0])))
def fit(X,y,w,reg=.003):
 # Weighted training statistics only. Constants vanish by centring.
 w=w/np.sum(w)
 mu=w@X
 scale=np.sqrt(np.maximum(1e-8,w@((X-mu)**2)))
 X=np.column_stack([np.ones(len(X)),np.clip((X-mu)/scale,-5,5)])
 from scipy.special import expit
 def f(beta):
    pred=X@beta
    cost=w@np.logaddexp(0,(1-2*y)*pred)+.5*reg*np.dot(beta[1:],beta[1:])
    grad=(w*(expit(pred)-y))@X
    grad[1:]+=reg*beta[1:]
    return cost,grad
 result=minimize(f,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':600,'ftol':1e-12,'gtol':1e-8})
 if not result.success:raise RuntimeError(result.message)
 return dict(mu=mu.tolist(),scale=scale.tolist(),beta=result.x.tolist(),iterations=result.nit)
def use(X,fit):
 return fit['beta'][0]+np.clip((X-fit['mu'])/fit['scale'],-5,5)@fit['beta'][1:]
from mirror import mirror
def length_swaps(L):
 # exchange neighbouring lengths, cyclically rotate last 3 when odd
 i=np.argsort(L,kind='stable')
 a=i.copy();n=len(i)-(3 if len(i)%2 else 0)
 if len(i)==1:return i
 a[:n]=i[:n].reshape(-1,2)[:,::-1].ravel()
 if len(i)%2:a[-3:]=np.roll(i[-3:],1)
 result=np.empty(len(i),int);result[i]=a
 return result
base_cols=['confidence_raw_min','confidence_raw_max','confidence_sm_min','confidence_sm_max','log_length','relative_length','neighbor_ratio','neighbor_margin','border_over_length','relative_change','absolute_change','worst_travel','mean_travel','raw_competition','filtered_competition','radius','mirror','corroborating_distance_raw','corroborating_distance_sm']
photo_cols=['min_prominence','mean_prominence','max_asymmetry','mean_asymmetry','saddle','min_brightness','gap']
def corroboration(pts,other):
 if not len(other):return np.full(len(pts),8.)
 return np.minimum(8.,cKDTree(other[:,:2]).query(pts,k=1)[0].max(axis=1))
def predictors(x,A,B,e,link,U,V,token):
    # Select from raw nearest-neighbour candidates for which both endpoints have distinct links.
    k=np.flatnonzero((link>=0).all(axis=1))
    e=e[k];link=link[k]
    if not len(k):return k,np.empty((0,len(base_cols)+len(photo_cols))),np.array([],int)
    assert np.all(link[:,0]!=link[:,1])
    p=A[e,:2];q=B[link,:2]
    L=np.linalg.norm(p[:,1]-p[:,0],axis=1)
    scale=np.maximum(1.,L)
    sm=np.linalg.norm(q[:,1]-q[:,0],axis=1)
    travel=np.linalg.norm(q-p,axis=2)
    rawC=np.sort(A[e,2],axis=1);smC=np.sort(B[link,2],axis=1)
    neighbor=cKDTree(A[:,:2]).query(A[:,:2],k=3)[0][:,1:]
    pitch=max(1.,float(np.median(neighbor[:,0])))
    tail=np.minimum(4*pitch,neighbor[:,1])
    def competition(pt,other):
        # Distance margin between the closest and second closest alternative.
        d=cKDTree(other[:,:2]).query(pt,k=2)[0]
        return np.minimum(8,d[:,:,1]-d[:,:,0]).min(1)
    smaller=neighbor[e,0].min(axis=1)
    margin=(tail[e]-neighbor[e,0]).min(axis=1)
    boundary=np.minimum(p,np.array(x.shape[::-1])-1.-p).min(axis=(1,2))
    sym=mirror(A[:,:2],x.shape)[0]
    sy=np.minimum(2.,np.nan_to_num(sym,nan=2.))[e].max(1)
    arr=np.column_stack([rawC,smC,np.log(scale),np.minimum(L/pitch,4.),smaller/scale,margin/scale,np.minimum(boundary/scale,2.),np.abs(sm-L)/scale,np.abs(sm-L),travel.max(1),travel.mean(1),competition(p,B),competition(q,A),np.clip(.37*L,1.5,6),sy,corroboration(p,U),corroboration(q,V)])
    lo,hi=np.percentile(x,[1.,99.])
    x=np.clip((x-lo)/max(1e-12,hi-lo),-1.,2.)
    pix=raw_features(x,p)

    # Exchange adjacent lengths. Singleton frames cannot move.
    move=length_swaps(L)
    assert len(k)==1 or (move!=np.arange(len(k))).all()
    z=np.column_stack([arr,pix]);assert z.shape==(len(k),len(base_cols+photo_cols))and np.isfinite(z).all()
    return k,z,move
def frame_stream(ds,tag):
    keys=idx(ds)
    other='starter'if tag=='unet'else'unet'
    for i,(r,x,(a,b,e,links),(u,v,_,_))in enumerate(zip(keys,scans(ds),predictions(ds,tag),predictions(ds,other),strict=True)):
        k,X,move=predictors(x,a,b,e,links,u,v,'118identity/'+ds+'/'+tag+'/'+r['image_id'])
        yield i,k,X,move
def matrices(ds,tag):
    all_k=[];all_X=[];all_m=[];cuts=[0]
    for i,k,X,move in frame_stream(ds,tag):
        all_k.append(k);all_X.append(X);all_m.append(move+cuts[-1]);cuts.append(cuts[-1]+len(k))
    return dict(cut=np.array(cuts),k=np.concatenate(all_k),X=np.concatenate(all_X),move=np.concatenate(all_m))
