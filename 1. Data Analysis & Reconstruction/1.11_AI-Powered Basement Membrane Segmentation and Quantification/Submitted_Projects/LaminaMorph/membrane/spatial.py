"""Exploratory 2D alignment. Coordinates are x,y at the working resolution."""
import cv2 as cv
import numpy as np
from itertools import combinations

def resize(a,limit=1400,mask=False):
    h,w=a.shape
    f=min(1.,limit/max(h,w))
    return cv.resize(a,(round(w*f),round(h*f)),interpolation=cv.INTER_NEAREST if mask else cv.INTER_AREA)
def overlay(a,m,alpha=.65):
    out=cv.cvtColor(a,cv.COLOR_GRAY2RGB)
    q=m>0
    out[q]=out[q]*(1-alpha)+np.array([0,246,214])*alpha
    return out

def register(images,ref):
    # Similarity transforms allow rotation, translation and different magnifications.
    sift=cv.SIFT_create(nfeatures=4200,contrastThreshold=.015)
    features=[sift.detectAndCompute(a,None) for a in images]
    edges=[]
    for i,j in combinations(range(len(images)),2):
        k,d=features[i];l,e=features[j]
        if d is None or e is None or len(e)<2:continue
        pairs=cv.BFMatcher().knnMatch(d,e,k=2)
        good=[a for a,b in pairs if a.distance<.74*b.distance]
        if len(good)<10:continue
        x=np.float32([k[a.queryIdx].pt for a in good])
        y=np.float32([l[a.trainIdx].pt for a in good])
        M,ok=cv.estimateAffinePartial2D(x,y,method=cv.RANSAC,ransacReprojThreshold=3)
        if M is None:continue
        n=int(ok.sum());q=ok.ravel()>0
        if n<10 or n<.35*len(good) or not .04<np.linalg.det(M[:,:2])<25:continue
        if min(np.linalg.norm(np.ptp(x[q],axis=0)),np.linalg.norm(np.ptp(y[q],axis=0)))<40:continue
        edges.append((n,i,j,np.vstack([M,[0,0,1]])))
    poses={ref:np.eye(3)};log=[]
    while True:
        candidates=[t for t in edges if (t[1] in poses)!=(t[2] in poses)]
        if not candidates:break
        n,i,j,M=max(candidates,key=lambda t:t[0])
        if i in poses:i,j,M=j,i,np.linalg.inv(M)
        poses[i]=poses[j]@M
        log.append(dict(source=i+1,target=j+1,inliers=n))
    corners=[]
    for i,H in poses.items():
        h,w=images[i].shape
        corners.extend((H@np.array([[0,w,w,0],[0,0,h,h],[1]*4]))[:2].T)
    low=np.floor(np.min(corners,axis=0));size=np.ceil(np.max(corners,axis=0)-low)
    f=min(1,2800/size.max());wh=tuple(np.maximum(1,np.ceil(size*f)).astype(int))
    T=np.array([[f,0,-low[0]*f],[0,f,-low[1]*f],[0,0,1]])
    out=np.zeros(wh[::-1],np.uint8);count=np.zeros_like(out)
    # Insert higher magnification fields last
    for i in sorted(poses,key=lambda k:-np.linalg.det(poses[k])):
        H=T@poses[i];poses[i]=H
        a=images[i]
        q=cv.warpPerspective(np.ones_like(a),H,wh)>0
        out[q]=cv.warpPerspective(a,H,wh)[q];count[q]+=1
    return out,count,poses,log

def propagate(stack,mask,ref):
    """Backward dense flow from each target to its neighbor. Exclude inconsistent round trips."""
    h,w=mask.shape
    xy=np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype('float32')
    masks=np.zeros((len(stack),h,w),np.uint8);valid=np.zeros_like(masks)
    masks[ref]=mask>0;valid[ref]=1
    def flow(a,b):return cv.calcOpticalFlowFarneback(a,b,None,.5,5,31,5,7,1.5,0)
    for step in (1,-1):
        for i in range(ref+step,len(stack) if step==1 else -1,step):
            j=i-step
            f=flow(stack[i],stack[j]);back=flow(stack[j],stack[i])
            p=xy+f
            def warp(a,interp=cv.INTER_NEAREST):return cv.remap(a,p,None,interp)
            ok=np.linalg.norm(f+warp(back,cv.INTER_LINEAR),axis=2)<2
            valid[i]=warp(valid[j])*ok
            masks[i]=warp(masks[j])*valid[i]
    return masks,valid
