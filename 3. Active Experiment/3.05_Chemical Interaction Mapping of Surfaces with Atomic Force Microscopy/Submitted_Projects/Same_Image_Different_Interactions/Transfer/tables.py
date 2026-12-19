"""Synthetic HDF5 builder. Only the ordinary API operates on these tables."""
from fractions import Fraction as F
from math import factorial
from hashlib import sha256
import numpy as np
import h5py

def moment(r):
    return sum((r*.4/2)**(2*i)/(factorial(i)*factorial(i+1)) for i in range(21))


def write_table(path,row):
    grid_x=np.arange(-36,37,dtype=float)/8
    grid_y=np.arange(-1,2,dtype=float)/4
    z=np.arange(1750,2351,dtype=float)/500
    x,y=np.meshgrid(grid_x,grid_y)
    e,k,q,h,b,c = (float(F(row[n])) for n in
                 ('ex','carrier','slow','third','carrier_field','slow_field'))
    f=np.sqrt(1-e**2)
    axis=e*x+f*y
    cross=-f*x+e*y
    collinear=row['group']=='Q'
    if collinear:
        ratio=((k+q)/(k+h))**2*moment(k+q)/moment(k+h)
    else:
        ratio=float(F(row['ratio']))
    # Components are gradients, apart from one overall minus sign.
    rays=[(k,b*row['sign'],k*axis-np.pi/2,(e,f)),(q,c,q*axis,(e,f)),
          (h,c*ratio,h*(axis if collinear else cross),(e,f) if collinear else (-f,e))]
    vectors=[]
    for r,g,phase,(i,j) in rays:
        vectors.append((r,np.stack([g*i*np.sin(phase),g*j*np.sin(phase),g*np.cos(phase)])))
    chi=.1335147195
    slab=-1200*chi*(z*z+.4**2/4)/(z*z-.4**2)**3.5
    data=np.broadcast_to(slab,(*x.shape,len(z))).copy()
    for r,p in vectors:
        for s,v in vectors:
            rate=r+s
            a=-5*chi*rate**2*moment(rate)*np.exp(-rate*(z-4))
            data+=np.sum(p*v,axis=0)[...,None]*a
    dummy=np.broadcast_to(.05*np.exp(-2*(z-4)),data.shape)
    arrays=dict(x=grid_x,y=grid_y,z=z,FrequencyShift=data,Current=dummy)
    with h5py.File(path,'x') as handle:
        handle.attrs.update(axis_order="y,x,z",data_description="Clean continuous synthetic conservative patterned surface",
                resonance_frequency=30000.,resonance_frequency_unit="Hz",
                oscillation_amplitude=40.,oscillation_amplitude_unit="pm")
        for name,value in arrays.items():
            handle.create_dataset(name,data=np.ascontiguousarray(value,dtype='<f8'),track_times=False)
    with h5py.File(path,'r') as handle:
        for name,value in arrays.items():
            assert np.array_equal(value,handle[name][:])
    assert np.isfinite(data).all()
    rays=[data[1,4,:],data[1,68,:],data[1,36,-2:]]
    span=max(max(t) for t in rays)-min(min(t) for t in rays)
    slope=max(max(abs(np.diff(t))) for t in rays)*500
    # R1 table gate. Check each knot against a separate closed form.
    from physical import absolute_shift
    from intervals import I
    worst=I(0)
    for xx,values in zip((-4,4,0),rays,strict=True):
        for zz,obs in zip(z[-len(values):],values,strict=True):
            gap=abs(I(F.from_float(float(obs)))-absolute_shift(row,xx,I(F.from_float(float(zz)))))
            if gap.h>worst.h:
                worst=gap
    fingerprint=lambda a:sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
    return dict(sha256_arrays={k:fingerprint(v) for k,v in arrays.items()},
                input_span_Hz=float(span),max_z_slope_Hz_A=float(slope),checked_knots=sum(map(len,rays)),
                max_knot_error_Hz_le=worst.as_str(14)[1],
                admitted=bool(span<5.99 and slope<99 and worst<I('1e-10')))
