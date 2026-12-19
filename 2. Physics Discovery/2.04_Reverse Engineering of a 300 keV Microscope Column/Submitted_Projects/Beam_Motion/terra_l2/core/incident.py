"""Magnetic entrance transport, exit spot moments and relative transmission ratios.

Physical source settings and voltages come only from public design and prior angular quadrature.
"""
import numpy as np, math
from numba import njit,prange
from .protocol import ROOT
from emtwin.RaySim import _dp_segment
from .magnet import B,WIENS
STEPS=np.loadtxt(ROOT/'docs/steps.txt')
CC=np.loadtxt(ROOT/'docs/launch.txt')
GL_X,GL_W=np.polynomial.legendre.leggauss(3)
@njit(cache=True)
def initial(tx,ty):
    v=(tx*tx+ty*ty)*1.e4
    x=0.;t=0.
    for i in range(len(CC)-1,-1,-1):
        x=CC[i,0]+x*v;t=CC[i,1]+t*v
    return np.array([tx*x,ty*x,tx*t,ty*t])

@njit(cache=True)
def ray(tx,ty,rounds,dips,zones,ze,linear=False):
    s=initial(tx,ty)
    hst=np.zeros(1);z=.300
    while z<ze-1.e-14:
        end=ze;step=.1
        for i in range(len(zones)):
            lo=zones[i,0];hi=zones[i,1]
            if lo<=z<hi:
                step=min(step,zones[i,2]);end=min(end,hi)
            elif z<lo<end:end=lo
        if step>=.099:
            s[0]+=(end-z)*s[2];s[1]+=(end-z)*s[3]
        else:
            _dp_segment(z,end,s,0.,step,hst,2.e-9 if linear else 1.e-8,1.e-20 if linear else 1.e-15,1.e-18 if linear else 1.e-13,rounds,4500.,STEPS,dips,WIENS)
        z=end
    return complex(s[0],s[1]),complex(s[2],s[3])

@njit(cache=True)
def entrance(p,q,depth=0):
    rounds=np.zeros((3,16));dips=np.zeros((1,9))
    zones=np.empty((5,3))
    zones[0,0]=.300;zones[0,1]=.48;zones[0,2]=.002
    count=1;nl=0;nd=0
    for i in range(3):
        if q[i]==0:continue
        z=p[4*i]*.001;a=p[4*i+1]*.001
        b=B[i]*q[i]*p[4*i+2]*(1.+q[i+9]*p[4*i+3])
        rounds[nl,0]=z;rounds[nl,1]=a;rounds[nl,2]=b;rounds[nl,5]=20.
        zones[count,0]=z-20*a;zones[count,1]=z+20*a;zones[count,2]=a*.37
        nl+=1;count+=1
    if q[18]!=0:
        nd=1
        z=p[36]*.001
        dips[0,0]=z-.005;dips[0,1]=z+.005;dips[0,2]=.002;dips[0,3]=1.
        # Align the gun drive to x. The source is rotationally symmetric.
        dips[0,4]=q[18]*p[37]*.001;dips[0,8]=8.
        zones[count,0]=z-.021;zones[count,1]=z+.021;zones[count,2]=.00125
        count+=1
    zones=zones[:count];rounds=rounds[:nl];dips=dips[:nd]
    za=p[51]*.001
    if nd:
        # Linear aperture placement around the public on-axis reference trajectory.
        dx=3.e-6
        rx,_=ray(0.,0.,rounds,dips,zones,za,True)
        mp,_=ray(dx,0.,rounds,dips,zones,za,True)
        mm,_=ray(-dx,0.,rounds,dips,zones,za,True)
        lin=(mp-mm)/(2.*dx)
    else:
        dx=1.e-8
        rx=0j
        lin=ray(dx,0.,rounds,dips,zones,za,True)[0]/dx
    # A physical scale before the aperture. Only its ratio is used if requested.
    m=abs(lin)
    if depth==0:return (m,0.,0.,0.)
    if m<.0022:m=.0022
    off=-rx/lin
    mean=0j;ms=0.
    na=depth if nd else 1
    for ir in range(3):
        ra=math.sqrt((GL_X[ir]+1.)/2.)*35.e-6/m
        wt=.5*GL_W[ir]/na
        for ia in range(na):
            ang=2.*math.pi*ia/na
            tx=ra*math.cos(ang)+off.real;ty=ra*math.sin(ang)+off.imag
            x,t=ray(tx,ty,rounds,dips,zones,1.61)
            if nd:mean+=wt*x
            ms+=wt*(x.real*x.real+x.imag*x.imag)
    if nd:
        a=math.pi/180.*p[38];mean*=complex(math.cos(a),math.sin(a))
    return (m,mean.real*1000,mean.imag*1000,math.sqrt(2.*max(0.,ms-abs(mean)**2))*1000)
@njit(cache=True,parallel=True)
def all_entrance(p,qs,depth):
    res=np.empty((len(qs),4))
    for i in prange(len(qs)):res[i]=entrance(p,qs[i],depth)
    return res
