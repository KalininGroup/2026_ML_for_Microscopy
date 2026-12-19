"""A sufficient amplitude, phase and stationary endpoint bound for the ideal ODE.

All constants are explicit inputs. This is not a solver error estimate or a
receiver calibration. The native numerical path must be separately qualified.
"""
from intervals import I, PI, exp, sin, cos, S

B=2*PI
Kp=8
Ki=300
gamma=PI*30000/2200
a=B*Kp+gamma
root=(a*a-4*B*Ki).sqrt()
slow=(a-root)/2
fast=(a+root)/2
COEFF='2.082692444774'
P=I('.32')
T=I('.72')


def bounds():
    assert slow>I('29.75') and fast>I('63.35') and fast<I('63.36')
    assert gamma>I('42.83') and gamma<I('42.84')
    coef=fast/B-Kp
    assert abs(coef-I(COEFF))<'1e-12'
    em=gamma/B*(sin(P)/cos(P)-P)
    assert em<I('.078') and sin(P)/cos(P)-P>P-sin(P)
    assert cos(P)>I('.949')
    # p gain from the range of actual inputs to the two low-pass modes.
    # Peak of (exp(-slow*t)-exp(-fast*t))/(fast-slow) by its derivative.
    lo=I('.02249381')
    hi=I('.02249382')
    def ds(t):
        return fast*exp(-fast*t)-slow*exp(-slow*t)
    assert ds(lo)>0 and ds(hi)<0
    gain=B*(exp(-slow*lo)-exp(-fast*hi))/(fast-slow)
    assert gain<I('.05079') and gain*(6+2*em)<P
    c=2*B/(fast-slow)
    assert c<I('.375')
    eta=gamma/B*c*(1/cos(P)-1)
    assert 1/cos(P)-1 > P**2/6
    assert eta<I('.137') and slow*(1-eta)>25
    # Entire .72 s at unchanged station. Dwell comprises .64+.08.
    # |D - nu*| <= (1 + c*abs(fast/B - Kp)) max_h |X_h - nu*|.
    assert 1/I('.038')>25 and fast<64
    residual=(6+em+64*120*T)*exp(-25*T)+I('1e-8')/(1-eta)
    drive=(1+c*abs(coef))*residual
    assert drive<I('.00017')
    return {'ideal_ODE_max_drive_error_Hz_le':drive.as_str(10)[1],
            'ideal_ODE_phase_rad_le':(gain*(6+2*em)).as_str(10)[1],
            'ideal_ODE_amplitude_fraction_ge':cos(P).as_str(10)[0]}
