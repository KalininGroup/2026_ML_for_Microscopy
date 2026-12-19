"""Estimate 36 downstream variables from even and odd command responses."""
from common import *
from scipy.optimize import least_squares
from emtwin.RaySim import _dp_segment,wavelength
from numba import njit
from design import lens,coils
import paraxial as P
import anchor

KEYS=[(e,k) for e in lens[1:] for k in P.KEYS]+[(e,k) for e in coils for k in ('z_mm','gain_mT_per_unit','rotation_deg')]
ST=np.asarray([scale(e,k) for e,k in KEYS])
MEAN=np.asarray([NOM[e].get(k,0.) for e,k in KEYS])
BRAGG=wavelength(300000.)/2.039e-10
EMPTY=np.empty((0,8))
UNITS=read(BASE/"l2/launch.json")["1.0"]

def pupil(frames,source=None):
    # At 800 mm, known source slope and radius or infer both from four lens-off observations.
    if source is None:
        rr=[anchor.infer_radius([0]*4+[r[k] for k in ("x","y","r")]) for r in frames[:4]]
        R=np.median(rr)*np.sqrt(2)/1.0011723041906193
        t=(R-.035)/(1610.-656.94)
        x=.035+(800.-656.94)*t
        return np.array([x/1000,t])
    a=np.asarray([[1.,1.,1.,1.,0.,0.]])
    z=P.forward(np.zeros(13),a)[0]
    target=P.forward(np.asarray(source),a)[0]
    base=np.linalg.norm(np.asarray(UNITS[0]).reshape(2,2),axis=1)
    return base*target[4:6]/z[4:6]

def encode(row):
    q=row['control'];i=q['i'];br=q['br']
    if br:
        if row.get('det') is None:return None
        x,y,r=row['det']['x'],row['det']['y'],0.
    else:
        if row['pixels']==0:return None
        x,y,r=row['x'],row['y'],row['r']
    return np.array([i,q['b'],q['d'],q['a'],q['sign'],int(br),x,y,r],float)

def layout(frames):
    mean=[];joint=[]
    for j in range(38):
        if 28<=j<34:continue
        rows=[encode(frames[j])]
        if j>=4:rows.append(encode(frames[j+34]))
        rows=[r for r in rows if r is not None]
        if not rows:continue
        joint.extend(rows)
        m=rows[0].copy();m[4]=0.
        if len(rows)==2:
            if m[5]:
                a=complex(*m[6:8]);b=complex(*rows[1][6:8])
                opts=b*1j**np.arange(4)
                b=opts[np.argmin(abs(opts-a))]
                b=(a+b)*.5
                m[6]=b.real;m[7]=b.imag
            else:m[6:]=(rows[0][6:]+rows[1][6:])/2.
        mean.append(m)
    return np.array(mean),np.array(joint)

@njit(cache=True)
def ray(X,row,pupil,spread):
    i=int(row[0]);b=row[1];d=int(row[2]);a=row[3];sign=row[4];br=row[5]>0
    rounds=np.zeros((1,16))
    if i>0:
        k=(i-1)*4
        rounds[0,0]=X[k]*.001;rounds[0,1]=X[k+1]*.001
        rounds[0,2]=b*X[k+2]*(1.+sign*X[k+3])
        rounds[0,5]=20.
    multi=np.empty((0,9))
    if a:
        m=24+d*3
        z=X[m]*.001;g=X[m+1]*a*.001;r=X[m+2]*np.pi/180.
        multi=np.array([[z-.005,z+.005,.002,1.,g*np.cos(r),-g*np.sin(r),0.,0.,8.]])
    assert multi.shape[1]==9
    n=4 if spread else 1
    xx=0.;yy=0.;sq=0.
    for j in range(n):
        v=np.zeros(4)
        if spread:
            side=1. if j<2 else -1.
            v[j%2]=side*pupil[0]/np.sqrt(2.)
            v[j%2+2]=side*pupil[1]/np.sqrt(2.)
        start=.8
        if br:
            start=.9;v[0]+=.1*v[2];v[1]+=.1*v[3];v[2]+=BRAGG
        _dp_segment(start,1.61,v,0.,.002,np.zeros(1),1e-10,1e-15,1e-13,rounds,300000.,EMPTY,multi,EMPTY)
        xx+=v[0];yy+=v[1];sq+=v[0]**2+v[1]**2
    x=xx/n;y=yy/n
    width=np.sqrt(max(0.,(sq/n-x*x-y*y)*1e6)+.056**2/6.)
    return 1000*x,1000*y,width

@njit(cache=True)
def values(q,rows,pupil,spread,active):
    X=MEAN+ST*q
    v=np.zeros((len(rows),3))
    for j,r in enumerate(rows):
        i,b,d,a,s,br,tx,ty,rad=r
        if active>=0 and active!=int(i)-1 and (active!=int(d)+6 or br>0):continue
        x,y,w=ray(X,r,pupil,spread)
        if br:
            d0=1.e300
            for turn in range(4):
                error=(x-tx)**2+(y-ty)**2
                if error<d0:
                    d0=error;v[j,0]=(x-tx)/.01;v[j,1]=(y-ty)/.01
                tx,ty=-ty,tx
        else:
            noise=np.hypot(.0007,.004*rad)
            v[j,0]=(x-tx)/noise;v[j,1]=(y-ty)/noise
            if i>=0 and spread:
                v[j,2]=(w-rad/1.0011723041906193)/np.hypot(.0007,.002*rad)
    return v

@njit(cache=True)
def jacobian(q,rows,pupil,spread):
    D=np.zeros((3*len(rows)+36,36));h=.001
    X=MEAN+q*ST
    for i in range(36):
        D[len(rows)*3+i,i]=1.
        if i<24 and i%4==3:continue
        block=i//4 if i<24 else 6+(i-24)//3
        d=np.zeros(36);d[i]=h
        a=values(q+d,rows,pupil,spread,block)
        b=values(q-d,rows,pupil,spread,block)
        D[:3*len(rows),i]=((a-b)*(.5/h)).ravel()
        if i<24 and i%4==2:
            for j,r in enumerate(rows):
                if int(r[0])!=block+1:continue
                gain=X[i];z=r[4]
                factor=z*gain/(1.+z*X[i+1])*ST[i+1]/ST[i]
                for k in range(3):D[j*3+k,i+1]=D[j*3+k,i]*factor
    return D

def estimates(q,cov):
    res={}
    for (e,k),x,s in zip(KEYS,MEAN+ST*q,ST*np.sqrt(np.diag(cov))):
        res.setdefault(e,{})[k]=[x,s]
    return res

def init(mean,rays):
    v=np.zeros(36)
    for r in mean[:4]:
        assert r[0]==-1
        d=int(r[2])
        ratio=complex(*r[6:8])/complex(*ray(MEAN,r,rays,False)[:2])
        v[25+d*3]=np.clip((abs(ratio)-1.)/.1,-2.4,2.4)
        v[26+d*3]=np.clip(np.angle(ratio,deg=True)/5.,-2.4,2.4)
    return v

def residual(v,rows,rays,sp):
    return np.r_[values(v,rows,rays,sp,-1).ravel(),v]

def stage(q,rows,rays,spread,steps,joint):
    lo=np.full(36,-2.5);hi=-lo
    if joint:lo[3:24:4]=0.;hi[3:24:4]=4.
    r=least_squares(residual,np.clip(q,lo+1e-8,hi-1e-8),args=(rows,rays,spread),jac=jacobian,
                   bounds=(lo,hi),max_nfev=steps,ftol=1e-6)
    cov=np.linalg.inv(r.jac.T@r.jac)
    return r.x,cov,np.sqrt(2*r.cost/len(r.fun)),r.nfev

def solve(frames,source=None,step_count=8):
    even,paired=layout(frames)
    rays=pupil(frames,source)
    initq=init(even,rays)
    first=stage(initq,even,rays,False,35,False)
    pooled=stage(first[0],even,rays,True,step_count,False)
    q=pooled[0]
    J=jacobian(q,paired,rays,True)
    z=residual(q,paired,rays,True)
    cov=np.linalg.inv(J.T@J)
    x=np.clip(q-cov@(J.T@z),-2.5,2.5)
    x[3:24:4]=np.clip(x[3:24:4],0,4.)
    linear=(x,cov,np.sqrt(np.mean((z+J@(x-q))**2)),1)
    joint=stage(x,paired,rays,True,step_count,True)
    return dict(pooled=pooled,linear=linear,joint=joint)
