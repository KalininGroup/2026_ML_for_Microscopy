"""Grid-level kinematics, validity, one-sided fits and engineering quantities."""
import numpy as np
import cv2 as cv
from motion import coords, sample
from baselines import support, inside


def supported(r0,r1,uv,pitch):
    p=coords(r0.shape,pitch)
    ok=support(r0,14)[::pitch,::pitch]
    dest=inside(support(r1,14),(p+uv).reshape(-1,2))
    return ok & dest.reshape(ok.shape)


def compose(previous,inc,old_valid,new_valid,pitch):
    """Sample an incremental grid at old material positions. Fail closed at bad links."""
    y,x=np.indices(old_valid.shape,dtype='f')
    loc=np.stack([x,y],-1)+previous/pitch
    h,w=old_valid.shape
    valid=old_valid & (loc[...,0]>=0)&(loc[...,0]<=w-1)&(loc[...,1]>=0)&(loc[...,1]<=h-1)
    # Require the entire interpolation stencil, including points carrying a barrier.
    ix,iy=np.floor(loc).astype(int).clip(0).transpose(2,0,1)
    for dx in (0,1):
        for dy in (0,1):
            valid &= new_valid[np.minimum(iy+dy,h-1),np.minimum(ix+dx,w-1)]
    return previous+sample(inc,loc),valid


def footprint(radius,shape):
    if not isinstance(radius,(int,np.integer)) or radius<1 or shape not in ('square','circle'):
        raise ValueError('Choose a positive integer strain radius and a square or circle')
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    return np.ones(x.shape,'u1') if shape=='square' else (x*x+y*y<=radius**2).astype('u1')


def slope(uv,valid,pitch,radius=2,shape='square'):
    # Symmetric least-squares fit with complete support.
    window=footprint(radius,shape)
    k=window*np.arange(-radius,radius+1,dtype='f')
    k/=pitch*np.sum(k*k)
    dx=cv.filter2D(uv,-1,k)
    dy=cv.filter2D(uv,-1,k.T)
    ok=cv.erode(valid.astype('u1'),window,borderType=cv.BORDER_CONSTANT,borderValue=0).astype(bool)
    return np.stack((dx,dy),axis=-1),ok


def mechanics(grad,ok,finite=True,plane_strain=False):
    E=(grad+grad.swapaxes(-1,-2))*.5
    if finite:
        E+=.5*(grad.swapaxes(-1,-2)@grad)
    E[~ok]=np.nan
    a,b,e=E[...,0,0],E[...,1,1],E[...,0,1]
    avg=(a+b)*.5
    half=np.hypot((a-b)*.5,e)
    result=dict(strain=np.stack((a,b,e),-1),strain_valid=ok,
                principal=np.stack((avg+half,avg-half),-1),max_shear=2*half)
    if plane_strain:
        result['eq_plane_strain']=np.sqrt(np.maximum(0,(2/3)*(a*a+b*b+2*e*e-(a+b)**2/3)))
    return result


def side_jumps(uv,usable,barrier,orientation,pitch):
    """Fit opposite half-planes and extrapolate to the same interface location.
    Positions and normals come from the learned classifier. No synthetic masks here.
    """
    jump=np.full_like(uv,np.nan)
    normal=np.full_like(uv,np.nan)
    points=np.argwhere(barrier)
    h,w=usable.shape
    radius=max(5,int(np.ceil(50/pitch)))
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1)
    offsets=np.stack((x,y),axis=1).astype('f')
    design=np.column_stack((np.ones(len(x)),offsets))
    for k in range(0,len(points),256):
        yy,xx=points[k:k+256].T
        a,b=orientation[yy,xx].T
        theta=np.arctan2(b,a)*.5
        n=np.stack((np.cos(theta),np.sin(theta)),axis=1)
        n[n[:,1]<0]*=-1
        tangent=np.stack((n[:,1],-n[:,0]),1)
        rows,cols=yy[:,None]+y,xx[:,None]+x
        inside=(rows>=0)&(rows<h)&(cols>=0)&(cols<w)
        rows=rows.clip(0,h-1)
        cols=cols.clip(0,w-1)
        ok=inside & usable[rows,cols]
        side=n@offsets.T
        v=uv[rows,cols]
        fits=[]
        accepted=np.hypot(a,b)>.25
        for direction in (-1,1):
            select=ok & (direction*side>1.3)
            W=select[:,:,None]*design
            gram=W.transpose(0,2,1)@W
            accepted &= (select.sum(1)>=8)&(np.linalg.eigvalsh(gram)[:,0]>.25)
            coeff=np.linalg.solve(gram+np.eye(3)*1.e-8,W.transpose(0,2,1)@v)
            residual=np.linalg.norm(design@coeff-v,axis=2)
            rms=np.sqrt((select*residual**2).sum(1)/np.maximum(1,select.sum(1)))
            accepted &= rms<.45
            fits.append(coeff[:,0])
        delta=fits[1]-fits[0]
        values=np.stack(((delta*n).sum(1),(delta*tangent).sum(1)),1)
        jump[yy[accepted],xx[accepted]]=values[accepted]
        normal[yy,xx]=n
    return jump,normal


def split_diagnostic(uv,mask,pitch):
    """Independent A-only screen. Predict held-out neighbours from opposing windows.
    The gain over one continuous plane is a diagnostic, not a physical crack label.
    """
    best=np.zeros(mask.shape,'f')
    for axis in (0,1):
        field=uv.swapaxes(0,axis)
        ok=mask.swapaxes(0,axis)
        if len(field)<9:
            continue
        def at(i):
            return field[4+i:len(field)-4+i]
        # Hold out the two central samples. Fit on offsets -4,-3,-2 and +2,+3,+4.
        left=(at(-4)+at(-3)+at(-2))/3
        right=(at(2)+at(3)+at(4))/3
        single=np.linalg.norm(at(-1)-(2*left+right)/3,axis=-1)+np.linalg.norm(at(1)-(left+2*right)/3,axis=-1)
        split=np.linalg.norm(at(-1)-left-(at(-2)-at(-4)),axis=-1)+np.linalg.norm(at(1)-right+(at(4)-at(2)),axis=-1)
        valid=np.logical_and.reduce([ok[k:k+len(field)-8] for k in range(9)])
        dest=best.swapaxes(0,axis)[4:-4]
        np.maximum(dest,np.where(valid,single-split-.1,0),out=dest)
    return best
