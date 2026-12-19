"""Reduced V3 optics with the documented public emtwin trace_kernel API.

The tables are team optical expansion coefficients, in SI, for the nominal
column. No detector frames, reference labels or fitted column values are inputs.
"""
import math
import numpy as np
from numba import njit
from tem_twin3 import edmore_emtwin
from .protocol import L

edmore_emtwin.load()
from emtwin.RaySim import trace_kernel, wavelength

COV = np.array([[0.00003524670277520847,0.00008134680094392498,9.801035086247289e-8,0.00011277024275644225],[-8.257216197477083e-8,-1.9012335594752555e-7,-2.0221782737635567e-10,-2.6375978933802015e-7],[1.947378054331182e-10,4.4685438559395715e-10,8.618509768115115e-13,6.205905052693747e-10],[-4.62685270558074e-13,-1.056814018471738e-12,-3.4430509781880047e-15,-1.4698311664374252e-12]])
CC = np.array([[0.004518184149369411,0.048820724605381206],[0.00409829756727129,0.010105249920158798],[0.00007021018412040129,0.0001693475725046529],[0.000001091540421516117,0.0000015232696459727737],[5.847553962066704e-9,-2.1876706964696983e-7],[2.312690824199006e-9,-4.68072620263609e-9],[-1.6694016419308012e-10,-8.319554140114949e-10]])
STEPS = np.array([[0.032,0.0015,-2366.968821,10],[0.038000000000000006,0.0015,2366.968821,10],[0.15,0.008,49250,10],[0.2,0.008,49250,10],[0.25,0.008,49250,10],[0.3,0.008,49250,10],[0.35,0.008,49250,10],[0.4,0.008,49250,10]])
GL_X, GL_W = np.polynomial.legendre.leggauss(3)
BRAGG = wavelength(300000.) / 0.2039e-9
EMPTY = np.zeros((0, 4))
WIENS = np.zeros((0, 7))
B = np.zeros(9)


def configure(nominal):
    # Called once in a fresh computation process, before the first JIT call.
    field = [nominal[n]["peak_field_T_at_1"] for n in L]
    if np.any(B) or not np.all(np.isfinite(field)) or min(field) <= 0:
        raise ValueError("invalid optical normalization")
    B[:] = field


@njit(cache=False)
def recorded(states, z0, ze, zones, rounds, voltage, steps, multis, linear, split):
    events = np.zeros((2 if split else 1, 8))
    if split:
        events[0, 0] = .900
    events[-1, 0] = ze
    values, live, _ = trace_kernel(states, np.zeros(len(states)), z0, events, zones,
                                    rounds, voltage, steps, multis, WIENS, 0,
                                    2.e-9 if linear else 1.e-8,
                                    1.e-20 if linear else 1.e-15,
                                    1.e-18 if linear else 1.e-13, False)
    if not live[-1].all():
        raise ArithmeticError("ray outside transport domain")
    return values[-1].copy()


@njit(cache=False)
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
    v = np.empty((nr, 4))
    for k in range(nr):
        t = 2.*math.pi*k/nr
        g = 0. if nr == 1 else 1./math.sqrt(2.)
        if nr > 4:
            g = math.sqrt(.5+(.28867513459481287 if k%2 else -.28867513459481287))
        v[k,0] = rad*g*math.cos(t)
        v[k,1] = rad*g*math.sin(t)
        v[k,2] = slope*g*math.cos(t)
        v[k,3] = slope*g*math.sin(t)
    intervals = zones[:nl+nd]
    if kick:
        v = recorded(v,.657,.900,intervals,rounds[:nl],300000.,EMPTY,multis[:nd],False,False)
        v[:,2] += BRAGG
        v = recorded(v,.900,1.610,intervals,rounds[:nl],300000.,EMPTY,multis[:nd],False,False)
    else:
        v = recorded(v,.657,1.610,intervals,rounds[:nl],300000.,EMPTY,multis[:nd],False,True)
    x = np.mean(v[:,0])
    y = np.mean(v[:,1])
    r2 = np.mean(v[:,0]**2 + v[:,1]**2) - x*x - y*y
    return x*1e3, y*1e3, math.sqrt(2.*max(0.,r2))*1e3

@njit(cache=False)
def many(p,settings,nr):
    out=np.empty((len(settings),3))
    for i in range(len(settings)):
        out[i]=propagate(p,settings[i],nr)
    return out

def vec(q):
    return np.array(q['lens']+q['branch']+[d[0] for d in q['dipole']]+[1. if q['specimen'] else 0.],float)

@njit(cache=False)
def initial(tx,ty):
    v=(tx*tx+ty*ty)*1.e4
    x=0.;t=0.
    for i in range(len(CC)-1,-1,-1):
        x=CC[i,0]+x*v;t=CC[i,1]+t*v
    return np.array([tx*x,ty*x,tx*t,ty*t])

@njit(cache=False)
def ray(tx,ty,rounds,dips,zones,ze,linear=False):
    s=initial(tx,ty)
    v = recorded(s.reshape(1,4), .300, ze, zones, rounds, 4500., STEPS, dips, linear, False)[0]
    return complex(v[0],v[1]),complex(v[2],v[3])

@njit(cache=False)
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
@njit(cache=False)
def all_entrance(p,qs,depth):
    res=np.empty((len(qs),4))
    for i in range(len(qs)):res[i]=entrance(p,qs[i],depth)
    return res

