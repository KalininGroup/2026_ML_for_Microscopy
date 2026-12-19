"""Post-seal sensitivity at published angles outside the supplied library.

Parameter conventions from the official Cascade Hunters kit and tbg-ipt.
Numbers from Călugăru et al. arXiv:2303.03429, Tables S30-S33 and S46-S49, xi=10 nm,
epsilon=6. Only the numerical constants necessary to reproduce these points.
"""
from pathlib import Path
import math,json
# gamma [meV], M [meV], v*, v*', v*'' [eV Angstrom], lambda/aM,
# U1, U2, W1, W3, J, K [meV]. Column xi = 10 nm.
EXTRA={
  (96,9):[1.192,13.141,-3.650,1.430,-.0074,.335,59.56,1.63,35.64,45.69,13.56,5.56],
  (96,8):[-12.414,13.265,-3.938,1.514,-.0388,.329,56.07,1.62,35.91,44.14,14.51,5.40],
  (96,7):[-26.197,13.323,-4.172,1.546,-.0539,.342,51.67,1.71,35.99,42.95,15.70,5.33],
  (98,9):[-1.195,11.342,-3.763,1.468,-.0113,.333,60.17,1.71,37.41,46.84,13.84,5.42],
  (98,8):[-15.051,11.303,-4.031,1.541,-.0384,.330,56.50,1.73,37.65,45.38,14.89,5.28],
  (98,7):[-28.990,11.229,-4.251,1.565,-.0511,.344,52.13,1.83,37.69,44.27,16.15,5.23],
  (112,9):[-20.023,-4.024,-4.329,1.664,-.0143,.337,63.36,2.56,50.87,56.61,16.54,4.55],
  (112,8):[-35.019,-4.843,-4.505,1.686,-.0245,.351,59.04,2.68,50.87,55.70,18.15,4.54],
  (112,7):[-49.658,-5.557,-4.658,1.671,-.0285,.359,55.57,2.77,50.69,55.04,19.60,4.60],
  (114,9):[-22.941,-6.529,-4.386,1.685,-.0127,.339,63.83,2.71,52.93,58.24,17.02,4.44],
  (114,8):[-38.037,-7.422,-4.554,1.702,-.0217,.353,59.47,2.83,52.90,57.40,18.67,4.45],
  (114,7):[-52.737,-8.196,-4.701,1.682,-.0252,.367,55.61,2.95,52.72,56.79,20.28,4.53],
}
def parameters(theta,eps,ratio,control=None):
    key=(round(theta*100),round(ratio*10))
    assert abs(key[0]/100-theta)<1.e-10 and abs(key[1]/10-ratio)<1.e-10
    x=EXTRA[key] if control is None else control
    gamma,m,v,vp,vpp,lam,u,u2,w1,w3,j,k=x
    # pi U_xi xi^2 / Omega_0, with |K|=1.703 A^-1 and U_xi=24 meV at epsilon=6
    aM=4*math.pi/(3*2*1.703*math.sin(math.radians(theta/2)))
    V=math.pi*24.0*100.**2/((math.sqrt(3)/2)*aM**2)
    s=6./eps
    thf=dict(THETA=theta,GAMMA=gamma,M=m,VSTAR=v*1000,VSTARP=vp*1000,VSTARPP=vpp*1000,LAM_AM=lam,
             U=u*s,U2=u2*s,W1=w1*s,W3=w3*s,J=j*s,KDH=k*s,V=V*s,XI=100.,WAV=.5*(w1+w3)*s)
    return dict(point=dict(theta=theta,w0w1=ratio,xi_nm=10,eps=eps),thf=thf,
                source='Calugaru et al. arXiv:2303.03429. THF table rows at 10 nm, interactions scaled as 1/epsilon.')

def write_params(path,theta,eps,w0w1):
    p=parameters(theta,eps,w0w1)
    Path(path).write_text(json.dumps(p,indent=2)+'\n')
    return p
