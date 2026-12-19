"""Private simulation backend. Policies receive only the measurement callback."""
from pathlib import Path
import math
import hashlib
import h5py
import numpy as np
from numba import njit

DATA = Path('_tmp/verified/CoPc_Current_FrequencyShift_clean.h5')


def load():
    with DATA.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != '441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398':
            raise ValueError('Unexpected data')
    with h5py.File(DATA) as h:
        return h['FrequencyShift'][:], h['Noise/FrequencyShift/zMeasured'][:], h['Noise/FrequencyShift/sigmaMeasured'][:]


@njit
def lookup(volume, x, y, z):
    if not (0 <= x <= 19.9 and 0 <= y <= 19.9 and 0 <= z <= 30):
        raise ValueError('drift outside data')
    x,y,z = 10*x,10*y,100*z
    i,j,k = min(int(x),198),min(int(y),198),min(int(z),2999)
    value = 0.
    for dx in range(2):
        for dy in range(2):
            line = volume[j+dy,i+dx]
            value += (1-abs(x-i-dx))*(1-abs(y-j-dy))*((1-z+k)*line[k]+(z-k)*line[k+1])
    return value


@njit
def rhs(vol, x, y, z, start, t, drift, u, b, dt):
    height = z + (start-z)*math.exp(-dt/.015)
    vx,vy,vz = drift
    df = lookup(vol,x+vx*(t+dt),y+vy*(t+dt),height+vz*(t+dt))
    phase = math.atan2(u.imag,u.real)
    return math.pi*28520/3000*(1-u)+2j*math.pi*(df-b-8*phase)*u,300*phase


@njit
def advance(vol,state,x,y,z,dwell,drift):
    t,start,u,b = state
    steps = math.ceil(dwell/.0005)
    h = dwell/steps
    for i in range(steps):
        a,c = rhs(vol,x,y,z,start,t,drift,u,b,i*h)
        d,e = rhs(vol,x,y,z,start,t,drift,u+a*h/2,b+c*h/2,(i+.5)*h)
        f,g = rhs(vol,x,y,z,start,t,drift,u+d*h/2,b+e*h/2,(i+.5)*h)
        j,k = rhs(vol,x,y,z,start,t,drift,u+f*h,b+g*h,(i+1)*h)
        u += h*(a+2*d+2*f+j)/6
        b += h*(c+2*e+2*g+k)/6
    return t+dwell,z+(start-z)*math.exp(-dwell/.015),u,b


def instrument(data, drift, noise, seed):
    vol,heights,sigma = data
    rng = np.random.default_rng(seed)
    state = (0.,0.,1+0j,lookup(vol,1.,1.,0.))
    def measure(x,y,z,dwell):
        nonlocal state
        state = advance(vol,state,float(x),float(y),float(z),float(dwell),drift)
        _,_,u,b = state
        phase = np.angle(u)
        return (b+8*phase+noise*rng.normal()*np.interp(z,heights,sigma),
                phase+noise*rng.normal()*.001)
    return measure


if __name__ == '__main__':
    import sys, time, os
    sys.path.insert(0,'_tmp/tip/TipVoxel-main')
    from TipVoxel_API import Simulator
    start = time.time()
    print('official replay',os.getpid(),time.ctime(),flush=True)
    data = load()
    errors = []
    for drift in [(0.,0.,0.),(.002,-.002,.0005)]:
        fast = instrument(data,drift,0,0)
        with Simulator(DATA,drift_velocity_a_per_s=drift) as api:
            api.reset(1.,1.,0.)
            for cmd in [(1.,1.,0.,.16),(10.,10.,0.,.008),(7.,15.,0.,.016),
                        (12.,5.,.5,.16),(9.,9.,.5,.01),(15.,12.,1.1,.15),
                        (7.,14.,1.1,.012),(1.,1.,6.,.16),(2.,4.,6.,.15)]:
                r = api.measure(*cmd)
                errors.append(np.abs(np.array(fast(*cmd))-[r.frequency_shift_hz,r.phase_error_rad]))
        print(drift,len(errors),np.max(errors,0),time.time()-start,flush=True)
    assert np.max(errors,0)[0] < .001 and np.max(errors,0)[1] < .0001
