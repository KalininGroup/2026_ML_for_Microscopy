"""Synthetic identities only. No model, sources, observations or trial are loaded."""
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import repeat15 as R


def test_envelopes():
    rates = np.array([.01,.1,.5])
    amp = np.array([[2.,-1.,.3],[-4.,2.,-.5],[.1,1.,.4]])
    elapsed = np.arange(12,dtype=float)
    bound, tri = R._envelopes(rates,amp,elapsed)
    for h in (0.,.4,4.,24.):
        later = np.exp(-(elapsed[:,None]+h)*rates) @ amp
        assert np.all(np.linalg.norm(later,axis=1) <= bound+1.e-12)
    assert np.all(bound <= tri+1.e-12)
    assert np.all(np.diff(bound)<=1.e-12)
    x = np.array([[0.,0.,0.],[1.,1.,1.],[2.,2.,2.]])
    n,k,cos = R._direction(x,-x)
    assert (n,k)==(2,2) and abs(cos+1.)<1.e-13


def test_nonmonotone_gate():
    def point(i,peak):
        return dict(peak_3d_nm=peak,rms_image_change_nm=0.,uniform_proxy_nm=.1,
                    uniform_forecast_nm=.12,triangle_nm=3.-.6*i, abel_nm=3.-.6*i)
    rows = [point(i,q) for i,q in enumerate((1.1,.7,1.3,.5,.4))]
    result = R._decisions(rows,1.,.2,4)
    gates = result["decisions"]
    assert result["stable_wait_s"]==3 and gates["first_acceptable"]["wait_s"]==1
    assert not gates["first_acceptable"]["all_later_integer_pass"]
    assert gates["four_corners"]["premature_grid_points"]==2
    assert gates["four_corners"]["seconds_vs_stable_wait"]==-3
    assert gates["abel"]["wait_s"]==4 and gates["abel"]["pair_wall_s"]==12
    assert R._decisions(rows,1.,2.,4)["stable_wait_s"] is None
    assert R._decisions(rows,.02,.001,4)["decisions"]["stable"]=={"wait_s":None}


def test_duplicate_control():
    # An algebraic single-decay pulse at the first positive edge of each
    # invented cycle. No original thermal solver, input grid or stage is used.
    prog=np.array([[0.,0.],[1.,1.],[2.,1.],[4.,0.]])
    beta=np.array([4.0,3.9,4.2,3.7])
    rate=.3
    def exact(net,knots,times):
        edges=knots[1:,0][np.diff(knots[:,1])>0.]
        ages=np.asarray(times)[:,None]-edges
        return np.sum(np.where(ages>=0,np.exp(-rate*ages),0.),axis=1,keepdims=True)
    def sensors(x,channels):
        assert tuple(channels)==R.CHANNELS
        q=np.zeros((len(x),4))
        a=np.array([.1,.2,.3,.4])
        for j in range(1,len(x)): q[j]=q[j-1]*a+(1.-a)*x[j]
        return q+beta
    def acquire(h,t,p,d):
        return dict(distorted_nm=h+2.*d[...,0]-3.*d[...,1]+d[...,2])
    ras=SimpleNamespace(acquire=acquire)
    phy=SimpleNamespace(exact=exact,readings=sensors,independent_balance=lambda net,p: {})
    net=SimpleNamespace(P=np.array([[1.,.3,1.5]]))
    t=np.array([[1.2,1.7],[2.1,3.6]])
    h=np.array([[0.,1.],[3.,4.]])
    x=exact(net,prog,np.arange(5))
    y=sensors(x,R.CHANNELS)
    pix=exact(net,prog,t.ravel()) @ net.P
    im=R._motion_maps(ras,h,t,pix)["distorted_nm"]
    cold=R._control(phy,ras,net,prog,h,t,x,y,pix,im)
    assert cold["peak_3d_nm"]==0 and cold["image_max_nm"]==0
    for wait in (0,3):
        free=np.exp(-rate*np.arange(wait+5)[:,None])*x[-1]
        lag=sensors(np.vstack((x[:-1],free)),R.CHANNELS)[4:]
        yr=y+(lag[wait:]-y[0])
        xr=x+free[wait:]
        assert R._constant_baseline_check(y[0],lag)<1.e-12
        phase=np.exp(-rate*t.reshape(-1,1))
        delta,dh=R._pixel_measurement(ras,h,t,pix,im,phase,np.array([np.exp(-rate*wait)]),x[-1]*net.P)
        q=R._check_join(phy,ras,net,prog,h,t,x,y,wait,xr,yr,pix+delta,im+dh)
        assert q["wall_s"]==8+wait and q["repeated_sensor_K"]<1.e-12
        try:
            R._check_join(phy,ras,net,prog,h,t,x,y,wait,xr,sensors(xr,R.CHANNELS),pix+delta,im+dh)
        except ValueError as e:
            assert "repeat sensor" in str(e)
        else:
            raise AssertionError("Uncharged thermometer reset was accepted")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    test_envelopes()
    test_nonmonotone_gate()
    test_duplicate_control()
    print("PASS synthetic modal bounds, signed directions, nonmonotone gate, unknown offsets, released sensor memory and paired-image arithmetic")
