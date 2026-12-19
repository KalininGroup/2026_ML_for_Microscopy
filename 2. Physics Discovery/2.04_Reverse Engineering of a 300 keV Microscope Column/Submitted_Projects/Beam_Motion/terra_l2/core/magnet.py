"""Independent moment prediction from public post-aperture fields.
No oracle calls. Units in internal integration are metres and radians.
"""
import numpy as np,math
from numba import njit,prange
from emtwin.RaySim import _dp_segment, wavelength
from .protocol import ROOT,L
from ..design import NOMINAL
B=np.array([NOMINAL[n]['peak_field_T_at_1'] for n in L])
COV=np.loadtxt(ROOT/'docs/source.txt')
BRAGG=wavelength(300000.)/0.2039e-9
STEPS=np.zeros((0,4))
WIENS=np.zeros((0,7))

@njit(cache=True)
def propagate(p,q,nr):
    # q contains the nine excitations, the hysteresis directions, x commands and the Au flag.
    rounds=np.zeros((9,16))
    multis=np.zeros((5,9))
    zones=np.empty((14,3))
    nl=0;nd=0
    for i in range(2,9):
        if q[i]==0.:continue
        pos=p[4*i]*.001
        a=p[4*i+1]*.001
        field=q[i]*B[i]*p[4*i+2]*(1.+q[i+9]*p[4*i+3])
        rounds[nl,0]=pos;rounds[nl,1]=a;rounds[nl,2]=field;rounds[nl,5]=20.
        zones[nl,0]=pos-20*a;zones[nl,1]=pos+20*a;zones[nl,2]=.50*a
        nl+=1
    for j in range(1,5):
        d=q[18+j]
        if d==0:continue
        zx=p[36+3*j]*.001
        u=p[37+3*j]*.001*d;t=p[38+3*j]*(math.pi/180.)
        multis[nd,0]=zx-.005;multis[nd,1]=zx+.005;multis[nd,2]=.002
        multis[nd,3]=1.;multis[nd,4]=u*math.cos(t);multis[nd,5]=-u*math.sin(t)
        multis[nd,8]=8.
        zones[nl+nd,0]=zx-.021;zones[nl+nd,1]=zx+.021;zones[nl+nd,2]=.00125
        nd+=1
    kick=q[23]
    dz=p[51]-656.94
    rad=COV[0,0]+dz*(COV[1,0]+dz*(COV[2,0]+dz*COV[3,0]))
    slope=COV[0,1]+dz*(COV[1,1]+dz*(COV[2,1]+dz*COV[3,1]))
    accx=0.;accy=0.;acc2=0.
    for k in range(nr):
        t=2.*math.pi*k/nr
        g=0. if nr==1 else 1./math.sqrt(2.)
        if nr>4:g=math.sqrt(.5+(.28867513459481287 if k%2 else -.28867513459481287))
        s=np.array([rad*g*math.cos(t),rad*g*math.sin(t),slope*g*math.cos(t),slope*g*math.sin(t)])
        hst=np.zeros(1)
        z=.657
        for iz in range(2):
            ze=.9 if iz==0 else 1.610
            while z<ze-1.e-14:
                end=ze;step=.1
                for i in range(nl+nd):
                    lo=zones[i,0];hi=zones[i,1]
                    if lo<=z<hi:
                        step=min(step,zones[i,2]);end=min(end,hi)
                    elif z<lo<end:end=lo
                if step>=.099:
                    s[0]+=(end-z)*s[2];s[1]+=(end-z)*s[3]
                else:
                    _dp_segment(z,end,s,0.,step,hst,1.e-8,1.e-15,1.e-13,rounds[:nl],3.e5,STEPS,multis[:nd],WIENS)
                z=end
            if iz==0 and kick:s[2]+=BRAGG
        accx+=s[0];accy+=s[1];acc2+=s[0]*s[0]+s[1]*s[1]
    x=accx/nr;y=accy/nr
    return x*1e3,y*1e3,math.sqrt(2.*max(0.,acc2/nr-x*x-y*y))*1e3

@njit(cache=True,parallel=True)
def many(p,settings,nr):
    out=np.empty((len(settings),3))
    for i in prange(len(settings)):
        out[i]=propagate(p,settings[i],nr)
    return out

def vec(q):
    return np.array(q['lens']+q['branch']+[d[0] for d in q['dipole']]+[1. if q['specimen'] else 0.],float)

def prior():
    from .protocol import PARAMS,Z,LW,H,G,DG,DR
    nom=NOMINAL
    mu=[];sig=[];scale=[]
    for n,k in PARAMS:
        v=nom[n].get(k,.00275)
        s={Z:2.,LW:v*.15,H:.002,G:.05,DG:.01,DR:5.}[k]
        mu.append(v);sig.append(s if k!=H else .0045/np.sqrt(12.));scale.append(s)
    mu,sig,scale=map(np.array,[mu,sig,scale])
    # Arm E. The L2 lenses have no hysteresis.
    mu[3:36:4]=0.0
    sig[3:36:4]=1e-5
    return mu,sig,scale
