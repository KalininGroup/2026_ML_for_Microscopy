"""Small deterministic arithmetic checks. No stored demonstration, fit, prior data or equipment."""
from pathlib import Path
import sys,io,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twin import *
from physics import Network, modes

def reject(f):
    try:f()
    except (ValueError,TypeError,RuntimeError,OSError):return
    raise AssertionError('Expected refusal')

def arithmetic():
    # Exactly solvable lumped-capacity heating ramp.
    body=Network(np.array([1.]),np.zeros((1,1)),np.array([2.]),np.array([0.]),np.zeros((1,3)))
    knots=np.array([[0.,0.],[1.,1.],[3.,1.],[4.,0.]])
    t=np.array([0.,1e-9,.01,.4,.9,1.])
    expect=t-(1-np.exp(-2*t))/2
    states=exact(body,knots,t)
    assert np.max(abs(states[:,0]-expect))<1e-13
    check=independent_balance(body,knots)
    assert check['max_method_delta_K']<1e-12 and check['max_energy_residual_J']<1e-12
    assert np.all(exact(body,knots*np.array([1,0]),t)==0)
    # Duplicate, reversed and irregular queries must preserve ordering.
    tt=np.array([4.,3.,1.25,3.,3.9,.125,.125])
    assert np.allclose(exact(body,knots,tt),exact(body,knots,tt[::-1])[::-1])
    reject(lambda:exact(body,knots,np.array([4.1])))
    reject(lambda:modes(Network(-body.C,body.G,body.S,body.V,body.P)))
    # Validate topology and signs without running a temperature history on the example device.
    E=apparatus();rates,_,_=modes(E)
    assert len(rates)==40 and rates.min()>0
    assert E.P.shape==(40,3) and np.max(abs(E.P.sum(axis=0)-[3.1,-1.5,.55]))<1e-12
    assert len(set(CORNERS.values()))==4 and max(CORNERS.values())<36
    z=np.zeros((3,40)); z[1:,0]=2.
    assert abs(readings(z,['SW'])[1,0]-BIAS[0]-2*(1-np.exp(-1/LAG[0])))<1e-12
    assert readings(z,['NE','NW']).shape==(3,2)
    reject(lambda:readings(z,['NE','NE']))
    reject(lambda:readings(z,[]))
    reject(lambda:readings(z,['bad']))
    print('PASS one-mode exact ramp, energy, passive graph, ordering, lagged sensors and channel refusals.')

def inputs():
    data=b'time_s,stage_rise_K\n0,0\n5,3\n9,3\n14,0\n'
    assert programme(data).shape==(4,2)
    for a,b in [(b'9,3',b'8,4'),(b'5,3',b'5.5,3'),(b'9,3',b'9,nan'),(b'14,0',b'14,-1'),
                (b'0,0',b'1,0'),(b'9,3',b'5,3'),(b'14,0',b'14,1')]:reject(lambda:programme(data.replace(a,b)))
    serp=b'row,column,time_s,x_nm,y_nm\n0,1,1,.5,-.5\n0,0,1.1,-.5,-.5\n1,0,1.3,-.5,.5\n1,1,1.4,.5,.5\n'
    t=trajectory(serp,2,1)
    assert t[0,0]==1.1 and t[0,1]==1.
    for a,b in [(b'1.1',b'1.'),(b'1.4',b'2.1'),(b'1,0,1.3',b'0,0,1.3'),(b',.5,-.5',b',1.,-.5')]:
        reject(lambda:trajectory(serp.replace(a,b),2,1))
    buf=io.BytesIO();np.save(buf,np.arange(64,dtype='f8').reshape(8,8),allow_pickle=False)
    assert surface(buf.getvalue()).shape==(8,8)
    reject(lambda:surface(buf.getvalue()+b'x'))
    buf=io.BytesIO();np.save(buf,np.array([[np.nan]*5]*5,dtype='f8'),allow_pickle=False)
    reject(lambda:surface(buf.getvalue()))
    print('PASS one ramp, reversed trace row, index, finite value, increments and support validation.')

def spatial():
    # The lateral contribution on this plane is exactly 2 dx - 3 dy.
    Y,X=np.indices((8,8));H=(2*X-3*Y).astype(float)
    t=np.array([[.5,1.],[1.5,2.]])
    shift=np.zeros((2,2,3));a=acquire(H,t,1.,shift)
    assert summarize(a)['height_rms_nm']==0
    shift[:]=[.5,-.25,-1.75]
    b=acquire(H,t,1.,shift);s=summarize(b)
    assert np.allclose(b['lateral_effect_nm'],1.75)
    assert s['height_rms_nm']==0 and s['twice_lateral_vertical_product_nm2']==-2*1.75**2
    shift[...,1]=99;reject(lambda:acquire(H,t,1.,shift))
    print('PASS planar bilinear response, displacement sign, XY–Z cancellation and outside-grid refusal.')

if __name__=='__main__':
    if not __debug__:sys.exit('Keep assertions enabled.')
    arithmetic();inputs();spatial()
