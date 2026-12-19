"""Independent scalar Larmor model constructed from public Titan 300 constants.

Use millimetres, tesla and volts. The acceleration and Glaser lens profiles are
the nominal YAML geometry. No generator, hidden values or detector labels.
"""
import numpy as np, math
from numba import njit
from common import NOM
from scipy.constants import e,m_e,c
EPS=e/(2*m_e*c*c)
K=e/(8*m_e)*1.e-6
rho=1e3*math.sqrt(2*m_e*300000.*(1+EPS*300000.)/e)
NAMES=['c1_lens','c2_lens','c3_lens']
KEYS=['z_mm','half_width_mm','gain','hysteresis']
MU=np.array([NOM[a].get(k,0.) for a in NAMES for k in KEYS]+[NOM['c2_aperture']['z_mm']])
SD=np.array([2.,1.2,.05,.002]*3+[2.])
B1=NOM['c1_lens']['peak_field_T_at_1']
B2=NOM['c2_lens']['peak_field_T_at_1']

@njit(cache=True)
def electro(z):
    # z in mm. Public accelerator steps use 10-width saturation.
    if z>=480.:return 0.,0.,1./(4*rho*rho)
    U=4500.;P=0.;Q=0.
    for i in range(8):
        if i==0:d=1.5;z0=32.;dv=-2366.968821
        elif i==1:d=1.5;z0=38.;dv=2366.968821
        else:d=8.;z0=150.+50.*(i-2);dv=49250.
        u=(z-z0)/d
        if u>=10.:U+=dv
        elif u>-10.:
            T=math.tanh(u);v=1-T*T
            U+=dv*.5*(1+T)
            P+=dv*.5*v/d
            Q-=dv*T*v/d**2
    f=U*(1.+EPS*U);g=(1.+2*EPS*U)/f
    return -.5*g*P,-.25*g*Q,K/f

@njit(cache=True)
def initial(h=.02):
    n=int(round(300/h))
    x=0.;t=1.;z=0.
    for j in range(n):
        z=j*h
        a,b,_=electro(z)
        c,d,_=electro(z+h*.5)
        e,f,_=electro(z+h)
        t1=a*t+b*x
        x2=t+h*.5*t1;t2=c*x2+d*(x+h*.5*t)
        x3=t+h*.5*t2;t3=c*x3+d*(x+h*.5*x2)
        x4=t+h*t3;t4=e*x4+f*(x+h*x3)
        x+=h/6*(t+2*x2+2*x3+x4)
        t+=h/6*(t1+2*t2+2*t3+t4)
    return x,t

@njit(cache=True,inline="always")
def glaser(z,center,width):
    a=(z-center)/width
    if abs(a)<20:return (401./(1.+a*a)-1.)/400.
    return 0.

@njit(cache=True)
def table(h):
    n=int(round(180/h))
    buf=np.zeros((2*n+1,3))
    for i in range(len(buf)):buf[i]=electro(300+i*h*.5)
    return buf

@njit(cache=True,fastmath=True)
def early(v,h,buf,init):
    # Single transfer from z = 300 to 480 mm, C2 and C3 tails included below.
    return init[0],init[1]

@njit(cache=True,fastmath=True)
def coefficients(z,v,b1,b2,b3):
    return b1*glaser(z,v[0],v[1])+b2*glaser(z,v[4],v[5])+b3*glaser(z,v[8],v[9])

@njit(cache=True,fastmath=True)
def trace(v,u,h,buf,init):
    c1,s1,c2,s2,c3,s3=u
    b1=c1*B1*v[2]*(1+s1*v[3])
    b2=c2*B2*v[6]*(1+s2*v[7])
    b3=c3*v[10]*(1+s3*v[11])
    x,t=init
    rot=0.;height=0.;slope=0.
    for seg in range(3):
        if seg==0:lo=300.;hi=480.
        if seg==1:lo=480.;hi=v[12]
        if seg==2:
            height=x;slope=t
            lo=v[12];hi=966. if c3 else 870.
        n=int(round((hi-lo)/h));dz=(hi-lo)/n
        B=coefficients(lo,v,b1,b2,b3)
        for j in range(n):
            z=lo+j*dz
            C=coefficients(z+.5*dz,v,b1,b2,b3)
            D=coefficients(z+dz,v,b1,b2,b3)
            if seg==0:
                a=buf[2*j,0];b=buf[2*j,1]-buf[2*j,2]*B*B
                c=buf[2*j+1,0];d=buf[2*j+1,1]-buf[2*j+1,2]*C*C
                e=buf[2*j+2,0];f=buf[2*j+2,1]-buf[2*j+2,2]*D*D
            else:
                a=0.;c=0.;e=0.;k=-1./(4*rho*rho)
                b=k*B*B;d=k*C*C;f=k*D*D
            v1=a*t+b*x
            x2=t+.5*dz*v1;v2=c*x2+d*(x+.5*dz*t)
            x3=t+.5*dz*v2;v3=c*x3+d*(x+.5*dz*x2)
            x4=t+dz*v3;v4=e*x4+f*(x+dz*x3)
            x+=dz/6.*(t+2*x2+2*x3+x4)
            t+=dz/6.*(v1+2*(v2+v3)+v4)
            rot+=dz*(B+4*C+D)/(12*rho)
            B=D
    # Rays fill the pupil. The Larmor coordinate can have either sign.
    rim=.035/height
    return height,slope,height*rim,(x+(1610.-hi)*t)*rim/math.sqrt(2.),(x+(800.-hi)*t)*rim,t*rim,rot

@njit(cache=True)
def many(v,controls,h,buf,init):
    out=np.empty((len(controls),7))
    for j,row in enumerate(controls):
        out[j]=trace(v,row,h,buf,init)
    return out

def controls(frames):
    return np.array([[q['c1'],q['s1'],q['c2'],q['s2'],q['b'] if q['i']==0 else 0.,q['sign']]
                      for q in [r["control"] for r in frames]],float)

from functools import lru_cache
@lru_cache(None)
def setup(h):return h,table(h),initial()
def forward(q,rows,h=.25):
    return many(MU+np.asarray(q)*SD,np.asarray(rows,float),*setup(h))

