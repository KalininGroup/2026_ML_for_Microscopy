"""Fresh first-party HDF5 tables for the stated induced-dipole energy.
No input scans, no vendor files, and no use of a former experiment's carrier.
"""
from pathlib import Path
import hashlib
from math import factorial
import numpy as np
import h5py

def aperture(s):
    return sum((s*.4/2)**(2*n)/(factorial(n)*factorial(n+1))for n in range(21))

def create(path,sigma):
    assert sigma in (-1,1)
    x=np.arange(-36,37,dtype=float)/8
    y=np.arange(-1,2,dtype=float)/4
    z=np.arange(1750,2351,dtype=float)/500
    k=.8
    modes=[(k,float(sigma),-np.pi/2)]
    for j in (.20,.35):
        p,q=k-j,k+j
        low,high=k+p,k+q
        u=(p/q)*(low/high)**2*aperture(low)/aperture(high)
        modes.extend([(p,1.,0.),(q,u,0.)])
    # Build the symmetric products in the full energy, not a mirror difference.
    chi=.1335147195
    slab=-1200*chi*(z*z+.4**2/4)/(z*z-.4**2)**3.5
    plane=np.broadcast_to(slab,(len(x),len(z))).copy()
    for j,(a,c,p) in enumerate(modes):
        for i,(b,d,q)in enumerate(modes[:j+1]):
            s=a+b
            factor=-5*chi*a*b*c*d*(1 if j==i else 2)*s*s*aperture(s)
            plane+=factor*np.outer(np.cos((a-b)*x+p-q),np.exp(-s*(z-4)))
    cube=np.broadcast_to(plane,(len(y),*plane.shape)).copy()
    dummy=np.broadcast_to(.05*np.exp(-2*(z-4)),cube.shape)
    arrays={'x':x,'y':y,'z':z,'Current':dummy,'FrequencyShift':cube}
    with h5py.File(path,'x')as out:
        out.attrs.update(axis_order="y,x,z",data_description="Clean continuous synthetic conservative mirror field",
                         resonance_frequency=30000.,resonance_frequency_unit="Hz",
                         oscillation_amplitude=40.,oscillation_amplitude_unit="pm")
        for name,value in arrays.items():
            out.create_dataset(name,data=np.ascontiguousarray(value,dtype='<f8'),track_times=False)
    return audit_table(path,sigma)

def audit_table(path,sigma):
    # Admission of the table independent of any observation. Validate entire visited rays.
    from truth import channel, I, F
    with h5py.File(path,'r')as f:
        dataset={k:np.ascontiguousarray(f[k][:],dtype='<f8')for k in f.keys()}
    x,y,z=(dataset[k]for k in 'xyz')
    v=dataset['FrequencyShift']
    assert np.array_equal(x,np.arange(-36,37)/8)and np.array_equal(z,np.arange(1750,2351)/500)
    assert np.array_equal(y,[-.25,0,.25]) and np.isfinite(v).all()
    assert all(np.array_equal(v[1],v[i])for i in (0,2))
    assert (v[:, :, 250].shape==(3,73)) and z[250]==4
    rays=[v[1,4,:],v[1,68,:],v[1,36,-2:]]
    span=max(max(a)for a in rays)-min(min(a)for a in rays)
    slope=max(max(abs(np.diff(a)))*500 for a in rays)
    assert span<5.99 and slope<99
    worst=I(0)
    for h,row in zip((-4,4,0),rays,strict=True):
        for zz,t in zip(z[-len(row):],row,strict=True):
            true=channel(h,I(F.from_float(float(zz))),sigma)
            error=abs(true-I(F.from_float(float(t))))
            worst=max(worst,error,key=lambda d:d.h)
    assert worst<I('1e-10')
    digest=lambda a:hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
    return dict(array_sha256={k:digest(a)for k,a in dataset.items()},
                native_input_span_Hz=float(span),max_z_slope_Hz_A=float(slope),
                max_knot_error_Hz_le=worst.as_str(14)[1],checked_knots=2*len(z)+2)
