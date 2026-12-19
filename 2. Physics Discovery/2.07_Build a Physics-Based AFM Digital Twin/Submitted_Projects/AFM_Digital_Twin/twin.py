"""Single flexural mode AFM. Length in nm, force in nN, E* in GPa, k in N/m."""
from dataclasses import dataclass
from math import cos, sin, sqrt, exp, pi, atan2, degrees, hypot, isfinite
import numpy as np


@dataclass(frozen=True)
class Settings:
    mode: str = "contact"
    k: float = 3.
    f0_hz: float = 100000.
    Q: float = 5.
    radius_nm: float = 12.
    cutoff_nm: float = 0.3
    free_nm: float = 6.
    ratio: float = 0.8
    load_nN: float = 2.
    kp: float = 0.12
    ki_hz: float = 9000.  # integral gain per second
    kd_s: float = 0.2e-6
    bandwidth_hz: float = 8000.
    cycles: int = 8     # per pixel
    steps: int = 96     # per cycle
    settle: int = 320   # extra cycles at first site
    travel_nm: float = 100.

    def __post_init__(self):
        if self.mode not in ("contact", "tapping"):
            raise ValueError("mode must be contact or tapping")
        for key, v in vars(self).items():
            if key == 'mode':
                continue
            if not isfinite(v) or v < 0 or (v == 0 and key not in ('kp','ki_hz','kd_s','settle')):
                raise ValueError(f"invalid {key}")
        if any(type(x) is not int for x in (self.steps, self.cycles, self.settle)):
            raise ValueError("integer steps, cycles and settle required")
        if self.steps < 32 or self.ratio >= 1:
            raise ValueError("need steps >= 32 and 0 < ratio < 1")


def force(gap_nm, hertz, adhesion_nN, cutoff_nm):
    """Gap zero is first contact, i.e. physical separation minus cutoff."""
    if gap_nm >= 0:
        return -adhesion_nN * (cutoff_nm / (gap_nm + cutoff_nm)) ** 2
    return hertz * (-gap_nm) * sqrt(-gap_nm) - adhesion_nN


def scan(height_nm, modulus_GPa=1., adhesion_nN=0.3, cfg=Settings(), *, waveform=False):
    """Scan one line or a 2-D array of independently settled rows, left to right.

    Material maps broadcast to the height array. Pixel channels summarize the
    last completed cycle except peak force (all cycles at the pixel). With
    waveform=True return the final cycle of each pixel along an extra axis.
    """
    h=np.asarray(height_nm, dtype=float)
    if h.ndim not in (1,2) or h.size == 0:
        raise ValueError("provide a nonempty line or raster")
    E, A = (np.broadcast_to(np.asarray(x,float),h.shape) for x in (modulus_GPa,adhesion_nN))
    if not all(np.isfinite(x).all() for x in (h,E,A)) or np.any(E<=0) or np.any(A<0):
        raise ValueError("use finite heights, positive moduli and nonnegative adhesion")
    if h.ndim == 2:
        rows=[scan(u,m,a,cfg,waveform=waveform) for u,m,a in zip(h,E,A)]
        return {k:np.stack([r[k] for r in rows]) for k in rows[0]}

    p=cfg
    tap=p.mode=="tapping"
    dt=2*pi/p.steps  # dimensionless time omega0*t
    drive=p.free_nm/p.Q if tap else 0.
    period=1/p.f0_hz
    alpha=1-exp(-2*pi*p.bandwidth_hz*period)
    basis=[(cos(j*dt),sin(j*dt),drive*cos(j*dt),drive*cos((j+.5)*dt),
            drive*cos((j+1)*dt)) for j in range(p.steps)]
    names=("z_nm","deflection_nm","amplitude_nm","phase_deg","mean_nN","peak_nN","error_nm")
    out={n:np.empty_like(h) for n in names}
    if waveform:
        for n in ("gap_nm","force_nN","motion_nm"):
            out[n]=np.empty((len(h),p.steps))
    q=v=last=0.
    z=integral=p.free_nm if tap else 0.
    k=p.k
    damping=1/p.Q
    cutoff=p.cutoff_nm
    for i,(surface,mod,adh) in enumerate(zip(h.tolist(),E.tolist(),A.tolist())):
        B=4*mod*sqrt(p.radius_nm)/3
        peak=-float("inf")
        for cycle in range(-p.settle if i==0 else 0,p.cycles):
            record=waveform and cycle==p.cycles-1
            offset=z-surface
            sx=sy=sq=sf=0.
            for j,(co,si,d1,d2,d4) in enumerate(basis):
                # Classical RK4 for q'' + q'/Q + q = drive + Fts/k.
                f=force(offset+q,B,adh,cutoff)
                if cycle>=0 and f>peak:
                    peak=f
                if record:
                    out["gap_nm"][i,j]=offset+q
                    out["force_nN"][i,j]=f
                    out["motion_nm"][i,j]=q
                sx+=q*co
                sy+=q*si
                sq+=q
                sf+=f
                a1=d1+f/k-q-damping*v
                q2=q+dt*v/2
                v2=v+dt*a1/2
                a2=d2+force(offset+q2,B,adh,cutoff)/k-q2-damping*v2
                q3=q+dt*v2/2
                v3=v+dt*a2/2
                a3=d2+force(offset+q3,B,adh,cutoff)/k-q3-damping*v3
                q4=q+dt*v3
                v4=v+dt*a3
                a4=d4+force(offset+q4,B,adh,cutoff)/k-q4-damping*v4
                q+=dt*(v+2*v2+2*v3+v4)/6
                v+=dt*(a1+2*a2+2*a3+a4)/6
                if not (-1e5<q<1e5):
                    raise ArithmeticError("unstable integration: increase steps or reduce sample jumps")
            amp=2*hypot(sx,sy)/p.steps
            mean=sq/p.steps
            err=p.free_nm*p.ratio-amp if tap else mean-p.load_nN/k
            if cycle==p.cycles-1:
                for name,value in zip(names,(z,mean,amp,degrees(atan2(sy,sx)),sf/p.steps,peak,err)):
                    out[name][i]=value
            # One PID update per period. Limit integral and command to scanner travel.
            integral=max(-p.travel_nm,min(p.travel_nm,integral+p.ki_hz*period*err))
            cmd=integral+p.kp*err+p.kd_s*(err-last)/period
            z+=alpha*(max(-p.travel_nm,min(p.travel_nm,cmd))-z)
            last=err
    return out


def separate(z_low, z_high, low_nN, high_nN, adhesion_nN=0.3):
    """Estimate relative relief by eliminating indentation at two known loads.

    Requires co-registered, baseline-referenced z scans, common constant
    adhesion, and a load-independent elastic modulus. No truth map is used.
    """
    if not 0 < low_nN < high_nN or adhesion_nN < 0:
        raise ValueError("expected increasing positive loads and nonnegative adhesion")
    u,v=np.asarray(z_low,float),np.asarray(z_high,float)
    if u.shape!=v.shape or not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("expected finite, registered scans of equal shape")
    r=((low_nN+adhesion_nN)/(high_nN+adhesion_nN))**(2/3)
    return (u-r*v)/(1-r)
