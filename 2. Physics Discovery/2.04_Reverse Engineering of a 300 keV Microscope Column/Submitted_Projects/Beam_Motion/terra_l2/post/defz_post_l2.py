"""L2 Titan: measure the four axial dipole positions. Lengths mm unless marked."""
from copy import deepcopy
from time import perf_counter
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

D = ("beam_deflector_upper", "beam_deflector_lower",
     "image_deflector_upper", "image_deflector_lower")
P = ("intermediate_lens", "projector_lens_1", "projector_lens_2")
S, C, NM = 900., 1610., 1e-6
PIX, PERIOD = .224, .000463
K = .476041366222255                      # 300 kV, inverse T mm
G = K * .001 * 9.99999977494              # direction cosine per mT
H = -1.46068627                           # -3/4 integral F(1-F) dz

class Reject(Exception):
    pass

def check(cond, msg):
    if not cond:
        raise Reject(msg)

def inv(p):
    """Inverse uniform disk split; signed displacement in effective radii."""
    check(.012 < p < .988, f"saturated split {p:.5g}")
    return brentq(lambda v: np.arcsin(v)+v*np.sqrt(1-v*v)-np.pi*(p-.5), -1., 1.)

def kick(x, L):
    # Complex x, real lever L. F is the normalized cumulative tanh dipole.
    # Exact free slope and cubic in-body correction.
    q = x/L
    for _ in range(2):
        r = abs(q)**2
        q = x/(L/np.sqrt(1-r) + H*r)
    return q

def projector(est, nom, lens, plane):
    """Image plane -> camera, using an isolated, cutoff-corrected Glaser lens."""
    z, a, gain = [est[lens][k][0] for k in ("z_mm","half_width_mm","gain")]
    check(z-20*a > max(plane,1020.) and z+20*a < C, "projection overlap")
    def transfer(B):
        def rhs(s, y):
            k = K*B*a/2 * (1-s*s/400)/(1+s*s)
            return y[1], -y[0]*k*k
        sol = solve_ivp(rhs, (-20,20), (z-20*a-plane,a), method="DOP853",
                        rtol=1e-9, atol=1e-10)
        x, d = sol.y[:,-1]
        return x + d*(C-z-20*a)/a
    B = brentq(transfer, 0., .30)
    return B/(gain*nom[lens]["peak_field_T_at_1"]), K*B*a*(1.0025*np.arctan(20)-.05)

class Block:
    def __init__(self, col, log):
        self.start = perf_counter()
        self.c, self.log, self.n = col, log, 0
        self.sc, self.ss = np.zeros(4), np.zeros(2)  # nm per unit, camera/specimen
        self.verify = {}

    def optics(self, c2, inserted=False, lens=None, exc=None):
        self.c.set_specimen(inserted)
        for name in ("c2_lens",) + P:
            self.c.set_lens(name, 0.)
        self.c.set_lens("c2_lens", c2)
        if lens:
            check(0 < exc < 2, "projection excitation")
            self.c.set_lens(lens, float(exc))

    def read(self, cmd, us, k=0, grating=False):
        for j, name in enumerate(D):
            u = cmd.get(j, 0j)
            check(max(abs(u.real),abs(u.imag)) < 9.99, "command clipping")
            self.c.set_deflector(name, float(u.real), float(u.imag))
        check(self.n < 52 and perf_counter()-self.start < 540, "budget")
        self.n += 1
        shot = self.c.acquire(exposure_s=us*1e-6, binning=16)
        im = np.asarray(shot["image"])
        self.E = float(shot["electrons"])
        check(im.shape == (256,256) and self.E > 6e4, "camera/dose")
        N = float(im.sum())
        if grating:
            return inv(1 - N/self.E)
        j = 128+k
        check(abs(N/self.E-1) < .04 and im[127:129,j-1:j+1].sum() > .999*N, "lost spot")
        return inv(im[:,j:].sum()/N) + 1j*inv(im[:128].sum()/N)

    def noise(self, R, grating=False):
        # Near the median, for a reversal pair. Finite ray AND Poisson noise.
        n = min(int(self.E), 1000000)
        return R*np.pi/4*np.sqrt(.5*(1/n + (2 if grating else 1)/self.E))

    def camera(self, z, g):
        # L2 public model: C1=1.65; C2 roots for geometric 3000,210,60 nm.
        # R below is the effective split radius including source/map blur.
        for c2,R,us in [(1.448597906,2994,48),(1.454009517,204,48),(1.454299443,53.7,120)]:
            self.optics(c2)
            for j in range(4):
                L = C-z[j]
                k = int(9.6*L*abs(g[j])/PIX)
                check(1 <= k < 100, "corner")
                X = k*PIX
                u = kick(X,L)/g[j]
                d = self.read({j:u}, us, k)
                if R < 100:
                    b = self.read({j:-u}, us, -k)
                    check(max(abs(d),abs(b)) < .24 and abs(d+b) < .075, "camera reversal")
                    d = (d-b)/2
                    self.sc[j] = np.hypot(self.noise(R), .025)/abs(u)
                g[j] *= 1 + R*NM*d/X     # g conditional on z; preserve (C-z)g later

    def grating(self, z, g):
        for j in (0,1):
            hi = 9.5*abs(g[j])
            fine = []
            for i,q in enumerate((.0004,.54*hi,.73*hi,hi)):
                self.optics(1.631086248 if i>=2 else 1.630745900, True)
                R = 21.7 if i>=2 else 77.7
                s = S-z[j]
                x = round(s*q/PERIOD)*PERIOD
                def one(sign):
                    u = kick(sign*x-.325j*PERIOD,s)/g[j]
                    return self.read({j:u}, (40,65,110,155)[i], grating=True)
                d = one(1)
                if i == 1:
                    check(abs(d) < .4, "phase unwrap")
                if i >= 2:
                    b = one(-1)
                    check(abs(b+d) < .05 and max(abs(d),abs(b)) < .24, "grating reversal")
                    d = (d-b)/2
                f = d*R*NM/x
                old = z[j]
                z[j] = S - s*(1+f)/(1-s*f/(C-S))
                if i >= 2:
                    fine.append((z[j], self.noise(R,True)*s*abs(g[j])/x))
                if i == 3:
                    (a,sa),(b,sb) = fine
                    check(abs(b-a) < .000065, "grating orders disagree")
                    z[j] = (b+.4*a)/1.4
                    self.ss[j] = np.hypot(np.hypot(sb,.4*sa)/1.4, .0011)
                g[j] *= (C-old)/(C-z[j])
            self.log(f"{D[j]} two-order difference {1000*(b-a):.4f} um")

    def image(self, j, z, g, lens, plane, exc, phi, center, primary):
        v = 1j*np.exp(-1j*phi)         # after rotation and negative magnification: -y
        L = z[1]-z[0]
        def commands(a, t):
            # Close at trial a. The image kick is conditional on its camera ruler.
            u = t*(a-z[1])/L
            for _ in range(2):
                walk = L*u/np.sqrt(1-u*u) - (a-z[1])*t/np.sqrt(1-t*t)
                walk += H*(u**3 + (u-t)*(u+t)**2 - t**3)
                u -= walk/L
            return {0:u*v/g[0], 1:(-t-u)*v/g[1], j:t*v/g[j]*(C-a)/(C-z[j])}
        trial = commands(center,.001)
        t = (.0092 if primary else .0076)/max(max(abs(x.real),abs(x.imag)) for x in trial.values())
        h = t*(C-plane)/(C-z[j])/NM     # object nm per mm of trial z
        check(h > 250, "weak pivot")
        def pair(a, us):
            u = commands(a,t)
            p = self.read(u,us)
            m = self.read({i:-x for i,x in u.items()},us)
            check(abs(m.real-p.real) < .08 and abs(m+p) < .42, "misclosure/map offset")
            return (m.imag-p.imag)/2
        if primary:
            self.optics(1.579629521,False,lens,exc)
            center -= 495*pair(center,32)/h
        self.optics(1.581841625 if primary else 1.561694414, False,lens,exc)
        lo = pair(center-13/h,60)
        hi = pair(center+13/h,60)
        check(lo < 0 < hi and .20 < hi-lo < .94, f"bracket {lo:.4f}/{hi:.4f}")
        R = 26/(hi-lo)
        root = center-(lo+hi)*.5*R/h
        split = self.noise(R)*np.hypot(lo,hi)/(hi-lo)
        if primary:
            res = pair(root,105)
            check(abs(res)*R < 1.2, "missed null")
            root -= .55*res*R/h
            split = np.hypot(.45*split, .55*self.noise(R))
        # Propagate the two measured products, NOT independent z and gain errors.
        u = commands(root,t)
        f = (plane-S)/(C-S)
        ref = np.hypot((1-f)*self.ss, f*self.sc[:2]) * np.abs([u[0],u[1]])
        ci = (plane-z[j])/(C-z[j])*self.sc[j]*abs(u[j])
        se = np.linalg.norm([split,*ref,ci,.015])/h
        self.log(f"{D[j]} {lens} {plane:.0f}: t={t*1000:.4f} mrad R={R:.2f} nm z={root:.9f}")
        return root,se

    def fit(self, sub):
        est = sub["estimates"]
        nom = self.c.nominal()
        check("c1_lens" not in est and "c2_lens" not in est, "requires L2")
        self.c.set_ht_offset(0.)
        self.c.set_deflector("gun_deflector",0.,0.)
        for l in ("c1_lens","c3_lens","mini_condenser","objective_lens","diffraction_lens"):
            self.c.set_lens(l,0.)
        self.c.set_lens("c1_lens",1.65)
        z0,sd = np.array([est[n]["z_mm"] for n in D],float).T
        z = z0.copy()
        g = np.array([G*est[n]["gain_mT_per_unit"][0]*np.exp(1j*np.deg2rad(est[n]["rotation_deg"][0])) for n in D])
        # Screen the wide-angle polynomial map using lens distance / half-width.
        choices = []
        for i,l in enumerate(P):
            r = (est[l]["z_mm"][0]-S)/est[l]["half_width_mm"][0]
            if (47,48,52)[i] < r < (79,78,72)[i]:
                choices.append((r+(0,3,14)[i],l,r,i))
        check(choices, "no qualified lens")
        choices.sort()
        self.camera(z,g)
        self.grating(z,g)
        b = (S-z[:2])/(C-S)
        err = NM*np.hypot((1+b)*self.ss, b*self.sc[:2])/abs(g[:2])
        out = list(zip(z[:2],err))
        for i,plane in enumerate((970.,1010.)):
            _,lens,r,k = choices[min(i,len(choices)-1)]
            exc,phi = projector(est,nom,lens,plane)
            for j in (2,3):
                a = z[j] if i==0 else out[j][0]
                v,s = self.image(j,z,g,lens,plane,exc,phi,a,i==0)
                # Residual odd camera-map allowance, based on public-model sweeps.
                s = np.hypot(s, (3.2e-5,4.7e-5,9e-5)[k]*(r/52)**5)
                if i == 0:
                    out.append((v,s))
                else:
                    self.verify[D[j]] = float(1000*(v-a))
                    check(abs(v-a) < min(.0018,.0003+5*np.hypot(s,out[j][1])), "second projection")
        for j,(v,s) in enumerate(out):
            check(abs(v-z0[j]) < 6*sd[j] and 0 < s < sd[j] and
                  abs(v-nom[D[j]]["z_mm"]) < 5.002, "z prior")
        return out

def post_step(col, sub, log=print):
    run = Block(col,log or (lambda s:None))
    new = deepcopy(sub)
    reason = ""
    try:
        out = run.fit(sub)
    except (Reject,ValueError,RuntimeError,ArithmeticError,OSError) as e:
        reason = str(e) or type(e).__name__
        run.log("defz guard: "+reason)
    else:
        for n,(z,s) in zip(D,out):
            new["estimates"][n]["z_mm"] = [float(z),float(s)]
    rows = {n+".z_mm":dict(old=list(sub["estimates"][n]["z_mm"]),
                            new=list(new["estimates"][n]["z_mm"])) for n in D}
    return new,dict(n_acquire=run.n,seconds=perf_counter()-run.start,guard_fired=bool(reason),
                    reason=reason,rows=rows,check_um=run.verify)
