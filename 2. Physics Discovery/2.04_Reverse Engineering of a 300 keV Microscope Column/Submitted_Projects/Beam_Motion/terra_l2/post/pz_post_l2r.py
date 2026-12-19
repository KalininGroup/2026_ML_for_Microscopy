"""L2 projection heights by two absolute rulers and signed nodal rays.

The local optics is *not* a copy of the fitted motor-to-pixel maps.
In particular it uses an azimuthal, population (not sample) projection
integral only to estimate a small odd aberration and its uncertainty.
All camera feedback, including the split offsets/slopes, is empirical.

Usage: out, info = post_step(col, sub[, log=print])
The submission is copied, not modified. The instrument is left commanded.
Only _Camera and _Levers.calibrate send commands. The local RaySim is
loaded through the public tem_twin3 bridge. Lengths: SI in optics; nm for
camera displacement, except z and its SD in mm at the submission boundary.
"""
import copy
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from tem_twin3 import edmore_emtwin
from tem_twin3.column_oracle.oracle import (
    NOMINAL_COLUMN, LENSES_ALL, DEFLECTORS_ALL)

__all__ = ("post_step",)

ROWS = tuple(LENSES_ALL[-4:])
BEAM = tuple(DEFLECTORS_ALL[1:3])
S, C, AP = .900, 1.610, .65694
L = C - S
PX, PERIOD = 14000., 463.                 # nm
C1 = 1.65
PROBE = 19.                              # paraxial radius at S, nm
# Randomization of our own *polar integration rule*, not a regression
# design or a camera seed. Can be changed for integration stability tests.
DESIGN_SEED = 0
# Conservative uncertainties fixed on L2 DEV 744-749; no fitted z shifts.
# The floor covers nonparaxial, illumination and profile approximations.
MODEL_UM = .10
RULER_NM = .017
MAP_PAD = (2.1, 1.3)      # leverage / pupil departures from the continuum limit


def check(q, msg):
    if not q:
        raise ValueError(msg)


def peak(u):
    return max(np.max(abs(u.real)), np.max(abs(u.imag)))


def cx(a):
    return a[..., 0] + 1j*a[..., 1]


class _Optics:
    """A local, axisymmetric model. No simulator maps or acquired rays."""
    def __init__(self, nom, E):
        edmore_emtwin.load()
        from emtwin.MicroscopeBuilder import build, load_tree
        from emtwin.RaySim import RaySim, Rays, wavelength
        self.Rays = Rays
        self.sc = build(load_tree(str(NOMINAL_COLUMN)))
        self.B = {}
        for l in LENSES_ALL:
            e = self.sc.element(l)
            self.B[l] = nom[l]["peak_field_T_at_1"]
            if l in E:
                e.z = e.center[2] = E[l]["z_mm"][0]*.001
                e.params["half_width"] = E[l]["half_width_mm"][0]*.001
                self.B[l] *= E[l]["gain"][0]
            e.params["peak_field"] = 0.
        self.rs = RaySim(self.sc, rtol=1.e-8)
        self.power("c1_lens", C1)
        self.drift = self.spot(C, 950.)
        self.drift2 = self.spot(C, 60.)
        self.broad = self.spot(S, 78.)
        self.fine = self.spot(S, 0.)
        self.image = self.spot(S, PROBE)
        y = self.rs.paraxial(0., [AP,S], 0., 1.)
        # Angular support for the aberration allowance.
        self.theta = (35.e-6*abs(y[1,1]/y[0,0]) +
                      1.15*wavelength(300000.)/.2039e-9 + 1.e-5)
        self.rule()

    def power(self, l, e):
        self.sc.element(l).params["peak_field"] = self.B[l]*e
        self.rs.refresh()

    def spot(self, z, rad):
        def f(e):
            self.power("c2_lens", e)
            p = self.rs.paraxial(0., [AP,z], 0., 1.)
            return p[1,0] - p[0,0]*(rad/35000.)
        e = brentq(f, 1.28, 1.86, xtol=1.e-13)
        self.power("c2_lens", e)
        return e

    def root(self, l):
        for n in ROWS:
            self.power(n, 0.)

        def B(e):
            self.power(l, e)
            return self.rs.paraxial(S,C,0.,1.)[0,0]

        e = brentq(B, 0., .85, xtol=1.e-13)
        check(abs(B(e)) < 1.e-9, "conjugacy")
        A,F,psi = self.rs.paraxial(S,C,1.,0.)[0]
        obj = self.sc.element(l)
        d = obj.z-S
        check(A < 0 and F < 0 and min(d,L-d) > 20*obj.params["half_width"],
              "not an isolated weak root")
        return e,A,F,psi,d

    def rule(self):
        # Integrate in t=radius**2 on [0,1]. Randomize the panel boundary
        # and every ring's azimuth. Antipodes and quarter-turns are exact.
        rng = np.random.Generator(np.random.Philox(DESIGN_SEED))
        x,w = np.polynomial.legendre.leggauss(6)
        h = rng.uniform(.3,.7)
        self.t = np.r_[h*(x+1)/2, h+(1-h)*(x+1)/2]
        self.w = np.r_[w*h/2, w*(1-h)/2]
        phi = rng.uniform(0, 2*np.pi, (len(self.t),1))
        self.rot = np.exp(1j*(phi+(np.pi/4)*np.arange(8)))

    def population(self, l, d, A, T, dz=0.):
        """Return population RMS, odd radial intercept and design SE (nm).

        Use rings spanning the diffraction cone, at a common specimen
        point (illumination radius << d*theta). The m=0 harmonic projects
        on {1,t,...,t**D}, D=1 (cubic) or 2 (quintic). Its value at zero
        is the integral with reproducing kernel K_D. Retain the finite
        sampling uncertainty, not any finite-design coefficient.
        """
        obj = self.sc.element(l)
        orig = obj.z
        obj.z = obj.center[2] = orig+dz
        self.rs.refresh()
        try:
            a,_,psi = self.rs.paraxial(S,C,1.,0.)[0]
            b = self.rs.paraxial(S,C,0.,1.)[0,0]
            t,w,r = self.t,self.w,self.rot
            x = T*1.e-9/A
            p = -x/d + self.theta*np.sqrt(t[:,None])*r
            X = np.zeros((p.size,4))
            X[:,0] = x
            X[:,2],X[:,3] = p.real.ravel(), p.imag.ravel()
            rays = self.Rays(S,X,np.zeros(len(X)),np.ones(len(X)),X[:,:2])
            Y,ok = self.rs.trace(rays, planes=[(C,"c")], apertures=False).at("c")
            check(ok.all(), "population trace")
            y = 1.e9*(np.exp(-1j*psi)*cx(Y).reshape(r.shape)-a*x-b*p)
        finally:
            obj.z = obj.center[2] = orig
            self.rs.refresh()

        # First harmonic dominates the map RMS. Odd in chief displacement
        # means EVEN in pupil angle: m=0 and the two m=2 harmonics.
        y1 = (y*r.conj()).mean(1)
        y0 = y.real.mean(1)
        y2 = 2*(y.real*(r**2)).mean(1)
        K = [np.ones_like(t), 4-6*t, 9-36*t+30*t*t]

        def residual(y, m, D):
            H = t[:,None]**(m/2+np.arange(D+1-m//2))
            z = np.linalg.solve(H.T@(w[:,None]*H), H.T@(w*y))
            return y-H@z

        def moments(D, N):
            rms = np.sqrt(.5*w@(abs(residual(y1,1,D))**2))
            bias = w@(K[D]*y0)
            # Linearized sampling variance of the intercept on two discs.
            # Integrate K(t,u)**2 over independent spatial radius u.
            k2 = sum((2*j+1)*K[D-j]**2 for j in range(D+1))
            f = residual(y0,0,D)**2 + .5*abs(residual(y2,2,D))**2
            return np.array([rms,bias,np.sqrt(w@(k2*f)/N)])
        # Rounded down effective sample sizes; not individual design rays.
        return np.array([moments(1,300), moments(2,800)])

    def power_error(self, l, row, e, d, dz, A, T):
        # Remaining power and shape sensitivity at the measured height.
        # Unlike a thin, exactly nodal lens, these derivatives are small
        # but not identically zero. Return a camera-plane uncertainty.
        obj = self.sc.element(l)
        z,a = obj.z,obj.params["half_width"]

        def radial():
            u = self.rs.paraxial(S,C,1.,0.)[0,0]
            v = self.rs.paraxial(S,C,0.,1.)[0,0]
            return T*(u-v/d)/A

        try:
            obj.z = obj.center[2] = z+dz
            self.power(l,e)
            y = radial()
            g,sg = row["gain"]
            self.power(l,e*(1.+sg/g))
            dg = radial()-y
            obj.params["half_width"] = a+1.e-3*row["half_width_mm"][1]
            self.power(l,e)
            da = radial()-y
            return np.hypot(dg,da)
        finally:
            obj.z = obj.center[2] = z
            obj.params["half_width"] = a
            self.power(l,e)


class _Camera:
    def __init__(self, col, start, log):
        self.o, self.start, self.log = col, start, log
        self.n, self.cost = 0, 0.
        for l in LENSES_ALL:
            col.set_lens(l, 0.)
        for c in DEFLECTORS_ALL:
            col.set_deflector(c, 0., 0.)
        col.set_ht_offset(0.)
        col.set_specimen(False)
        col.set_lens("c1_lens", C1)
        self.flux = 3.45e9               # pilot only, then use readback

    def set(self, l, e):
        check(0 <= e <= 2., "power range")
        self.o.set_lens(l, 0.)
        if e:
            self.o.set_lens(l, float(e))

    def read(self, uv, dose, b=16):
        check(self.n < 200 and time.monotonic()-self.start < 560., "budget")
        check(peak(uv) < 9.999, "steering range")
        for c,u in zip(BEAM,uv):
            self.o.set_deflector(c, float(u.real), float(u.imag))
        sec = float(dose/self.flux)
        self.n += 1
        im = self.o.acquire(exposure_s=sec, binning=int(b))
        self.cost += im["cost"]
        n = im["electrons"]
        self.flux = n/sec
        check(.7*dose < n < 1.3*dose, "dose")
        return im["image"],n

    def split(self, uv, j, dose):
        # Camera right of x=j and above y=0. No grey centroid rounding.
        b = min(16, int(abs(j)) & -int(abs(j)))
        a,n = self.read(uv, dose, b)
        k = 2048//b
        edge = k+j//b
        t = float(a.sum())
        check(.95 < t/n < 1.05 and a[:,edge-1:edge+1].sum() > .994*t,
              "camera collection or focus")
        return np.array([a[:,edge:].sum(), a[:k].sum()])/t, n


# One Cartesian marginal of an approximately uniform, defocused pupil.
_U = np.linspace(-1,1,4097)
_CDF = .5+(np.arcsin(_U)+_U*np.sqrt(1-_U**2))/np.pi


class _Levers:
    """Calibrate x and slope at the specimen with projections at S and C."""
    def __init__(self, E):
        z,g,r = np.array([[E[n][k][0] for n in BEAM] for k in
                          ("z_mm","gain_mT_per_unit","rotation_deg")])
        # ETA/sqrt(phi_hat(300 kV)) times integrated 10 mm clipped dipole.
        self.k = g * (476.04136622225474e-5*(1-.2*np.log1p(np.exp(-16))))
        self.x = (S-z*.001)*self.k
        self.r = np.deg2rad(r)
        self.grid()

    def grid(self):
        self.z = S-self.x/self.k
        h = (np.arange(.770125, S, .00025)[:,None]-self.z)/.002
        self.G = .5+.1*np.log(np.cosh(h+2.5)/np.cosh(h-2.5))

    def correction(self, v):
        # The dipole adds transverse direction cosine. Convert to slope
        # and integrate the excess all the way to the grating.
        nu = self.G@(v*self.k)
        dp = (1/np.sqrt(1-abs(nu)**2)-1)*nu
        return np.array([.00025*dp.sum(),dp[-1]])

    def cmd(self, x, p):
        goal = np.array([x,p])
        M = np.array([self.x,self.k])
        v = np.linalg.solve(M,goal)
        for _ in range(2):
            v = np.linalg.solve(M,goal-self.correction(v))
        return v*np.exp(-1j*self.r)

    def calibrate(self, cam, m):
        x0,k0,r0,z0 = self.x.copy(),self.k.copy(),self.r.copy(),self.z.copy()
        D = self.x+L*self.k
        for j,unit in enumerate(np.eye(2)):
            # Drift to a camera corner at a long single-coil throw.
            i = 16*round(8.5*D[j]/(16*PX*1.e-9))
            T = i*PX*1.e-9
            for c2,R in ((m.drift,948.),(m.drift2,56.)):
                cam.set("c2_lens", c2)
                v = unit*T/D[j]
                dx,dp = self.correction(v)
                v *= 1-(dx+L*dp)/T
                f,_ = cam.split(v*np.exp(-1j*self.r),i,80000)
                check(np.all(abs(f-.5)<.495), "drift bracket")
                y = T+R*1.e-9*cx(np.interp(f,_CDF,_U))
                D[j] *= abs(y)/T
                self.r[j] += np.angle(y)
        self.k = (D-self.x)/L
        self.grid()
        cam.o.set_specimen(True)

        def transmit(uv, dose=110000):
            a,n = cam.read(uv, dose)
            return float(a.sum()/n)

        for j,unit in enumerate(np.eye(2)):
            # The y command stays in the middle of the open strip.
            def edge(T):
                x = (T-.325j*PERIOD)*1.e-9
                v = unit*x/self.x[j]
                dx = self.correction(v)[0]
                f = transmit(unit*(x-dx)/self.x[j]*np.exp(-1j*self.r))
                check(.004 < f < .996, "grating bracket")
                return f

            cam.set("c2_lens", m.broad)
            for u in (.68,8.85):
                T = PERIOD*round(self.x[j]*u*1.e9/PERIOD)
                f = edge(T)
                self.x[j] *= 1.-76.*np.interp(f,_CDF,_U)/T
            # Two passes at near focus: the first need only know the
            # source width approximately. Reverse to cancel source offset.
            cam.set("c2_lens", m.fine)
            # 1.8 nm approximate sigma => 0.9 nm for the half-difference.
            for it in range(2):
                a,b = [edge(T*s) for s in (1,-1)]
                dx = .9*(ndtri(b)-ndtri(a))       # nm
                check(abs(a+b-1.) < .13 and (it==0 or abs(dx)<.21),
                      "inconsistent opposite bars")
                self.x[j] *= 1.+dx/T
        self.k = (D-self.x)/L
        self.grid()
        check(max(abs(self.z-z0))<.00025 and max(abs(self.r-r0))<.0006 and
              max(abs(self.k/k0-1))<.0006, "steering prior")

        # Independent check at a mixed-coil baseline, not another fit.
        j = int(8.9/peak(self.cmd(PERIOD*1.e-9,-4*PERIOD*1.e-9)))
        f = []
        for s in (1,-1):
            x = PERIOD*1.e-9*(j*s-.325j)
            f.append(transmit(self.cmd(x,-4*x)))
        err = .9*(ndtri(f[1])-ndtri(f[0]))
        cam.log("ruler dx ppm %s, mixed f %s, odd %.4f nm" %
                (np.round(1.e6*(self.x/x0-1),2),np.round(f,4),err))
        check(abs(err)<.11 and max(abs(np.array(f)-.5))<.09, "mixed grating")
        self.sx = max(RULER_NM,abs(err)*.65)           # nm on full throw
        cam.o.set_specimen(False)
        cam.set("c2_lens", m.image)


def _q(f):
    # Approximate normalized inverse split response, unit slope at 1/2.
    # Used for steering and one very local slope estimate, not as a PSF.
    return f*(1+.7*f*f+2*f**4)


class _Edge:
    """Camera coordinate is s*j*PX + w in *commanded*, signed camera nm."""
    def __init__(self, cam, levers, A, psi, d, j):
        self.cam, self.st, self.d, self.j = cam, levers, d, j
        self.x = np.exp(-1j*psi)*1.e-9/A

    def read(self, j, w, n):
        x = self.x*(j*PX+w)
        check(abs(w)<5000., "far split")
        f,ne = self.cam.split(self.st.cmd(x,-x/self.d),j,n)
        self.cam.log("  j=%+d w=%+.4f f=%.5f" % (j,w,f[0]))
        return f[0]-.5,ne

    def lock(self, s, w, W, span):
        # Empirical bracket: do not use a predicted map offset.
        data = []
        for _ in range(15):
            f,_ = self.read(s*self.j,w,30000)
            data.append((w,f))
            if abs(f)<.03:
                return data,W
            x,y = np.array(data).T
            lo = x[y<0].max(initial=-np.inf)
            hi = x[y>0].min(initial=np.inf)
            check(lo<hi, "nonmonotone split")
            good = [i for i in np.argsort(abs(y)) if abs(y[i])<.486]
            if good:
                i = good[0]
                for h in good[1:]:
                    if abs(y[i]-y[h])>.06 and (x[i]-x[h])*(y[i]-y[h])>0:
                        W = (x[i]-x[h])/(_q(y[i])-_q(y[h]))
                        break
                w = x[i]-W*_q(y[i])
                if not lo<w<hi:
                    if np.isfinite(lo+hi):
                        w = .5*(lo+hi)
                    elif np.isfinite(lo):
                        w = lo+.12*W
                    else:
                        w = hi-.12*W
            elif np.isfinite(lo+hi):
                w = (lo+hi)*.5
            else:
                r = max(span, .72*W, 1.4*np.ptp(x))
                w = lo+r if np.isfinite(lo) else hi-r
        raise ValueError("split bracket")

    def slope(self,data,W):
        # Measure the slope with a nearby flank, adding one if needed.
        w,f = data[-1]
        for _ in range(7):
            pts = [(x,y) for x,y in data if .065<abs(y-f)<.215 and abs(y)<.21]
            if pts:
                xx,ff = min(pts,key=lambda v:abs(abs(v[1]-f)-.125))
                W = (xx-w)/(_q(ff)-_q(f))
                check(1.<W<6500., "split slope")
                return W
            x = w-np.copysign((.115+abs(f))*W,f)
            y,_ = self.read(self.j,x,48000)
            check((x-w)*(y-f)>0, "flank response")
            data.append((x,y))
            W = (x-w)/(_q(y)-_q(f))
        raise ValueError("flank bracket")

    def measure(self, spread, W, even, J, direct):
        # Even offset is a free nuisance. Predict the other command
        # using only relative scales of common and antisymmetric motion.
        span = np.hypot(even,spread)
        a,W = self.lock(1,0.,W,span)
        x,f = a[-1]
        W = self.slope(a,W)
        wp = x-W*f
        g = (even**2-spread**2)/span**2
        b,_ = self.lock(-1,wp*g,W,max(2*even*spread/span,.22*span))
        x,f = b[-1]
        wm = x-W*f
        c,h = (wp+wm)*.5,(wp-wm)*.5
        dose = float(np.clip((4*W/J)**2,80000,650000 if W>425 else 240000))
        # Direct tracing is possible near quintic rejection.
        cap = 8192 if direct else 1000000

        def fine(k, c, h):
            ff = []
            v = 0.
            for s in (1,-1):
                f,n = self.read(s*k,c+s*h,dose)
                ff.append(f)
                nr = min(int(n),cap)
                v += .25*(1./nr+(1./n if n>nr else 0.))
            # Added response uncertainty proportional to extrapolation.
            se = .5*W*np.sqrt(v+.06**2*np.dot(ff,ff))
            return c-W*sum(ff)/2,h-W*(ff[0]-ff[1])/2,se,max(abs(np.array(ff)))

        for _ in range(3):
            c,h,sh,err = fine(self.j,c,h)
            if err<.013:
                break
        # A different throw tests the odd scale *and* common offset.
        k = 2*round(.34*self.j)
        ratio = k/self.j
        c2,h2,s2,err2 = fine(k,c,h*ratio)
        self.cam.log("  W %.2f c %.3f h %.3f other dh %+.3f dc %+.3f" %
                     (W,c,h,h2-ratio*h,c2-c))
        check(max(err,err2)<.032 and abs(h2-ratio*h)<6*np.hypot(sh*ratio,s2)+.16
              and abs(c2-c)<6*np.hypot(sh,s2)+.35, "split consistency")
        v = 1./(1./sh**2+(ratio/s2)**2)
        h = v*(h/sh**2+ratio*h2/s2**2)
        return h,np.sqrt(v)


def _allowance(terms):
    # The finite validation bracket near 1500 nm is uncertain. Mix
    # candidate orders, including a zero-bias direct-tracing alternative.
    (_,b3,s3),(_,b5,s5) = terms
    p3,p5 = np.clip((1800-terms[:,0])/900,0.,1.)
    prob = np.array([p3,(1-p3)*p5,(1-p3)*(1-p5)])
    mu = np.array([b3,b5,0.])
    # Leverage and mode uncertainty, not a matched finite-map correction.
    scale = np.array([MAP_PAD[0]*s3,MAP_PAD[1]*s5,0.])
    b = prob@mu
    return b,np.sqrt(prob@((mu-b)**2+scale**2)+(.12*b)**2)


def _position(l, m, cam, st, E):
    z,sz = E[l]["z_mm"]
    e,A,F,psi,d = m.root(l)
    cam.set(l,e)

    def cmd(j):
        x = j*PX*1.e-9/A*np.exp(-1j*psi)
        return st.cmd(x,-x/d)

    j = 1
    while j<60 and peak(cmd(j+1))<9.65:
        j += 1
    if j>=6:
        j -= j%2
    check(j>=3, "short baseline")
    T = j*PX
    # J in camera nm per micrometre z. Choose a ray which is nodal
    # for the *prior* d, not the unknown true d.
    J = -T*1.e-6*F*(L-d)/(d*A)
    terms = m.population(l,d,A,T)
    check(np.isfinite(terms).all(), "aberration estimate")
    r3,r5 = terms[:,0]
    r = round((r3 if r3<1500. else r5)/10.)*10.
    W = np.linalg.norm([np.pi/2*A*PROBE,40.,.45*r])
    cam.log("%s j=%d A=%.5f J=%.3f rms=%.1f/%.1f nm" % (l,j,A,J,r3,r5))
    edge = _Edge(cam,st,A,psi,d,j)
    h,sh = edge.measure(abs(J)*sz*1000.,W,max(8.,.26*r),J,r5>900.)
    cam.set(l,0.)

    # -h/(T+h) = change of radial magnification, including the small
    # odd bias. Translating a complete lens changes A by -F*dz and
    # B by F*((L-2*d)*dz-dz**2). Recompute the allowance at the first
    # measured z. Both times use the original, commanded pivot.
    obs = -T*h/(T+h)
    dz = 0.
    for it in range(2):
        if it:
            terms = m.population(l,d,A,T,dz)
        b,sb = _allowance(terms)
        linear = (obs-b)/J*1.e-6
        dz = 2*linear/(1.+np.sqrt(1.-4*linear/(L-d)))
    v = z+1000.*dz
    # This is a shared ruler error, NOT independent for the four signs.
    ruler = st.sx*abs(A)*np.linalg.norm(cmd(j))/8.85
    power = m.power_error(l,E[l],e,d,dz,A,T)
    su = np.linalg.norm([1.08*sh,ruler,sb,power])/abs(J)
    sd = np.hypot(su,MODEL_UM)*.001
    cam.log("  count %.3f ruler %.3f power %.3f alias %+.3f +/- %.3f nm; dz %+.3f sd %.3f um" %
            (sh,ruler,power,b,sb,dz*1.e6,sd*1000.))
    check(abs(v-z)<5.*sz and 0 < sd < .4*sz, "projection prior")
    return [float(v),float(sd)]


def post_step(col, sub, log=print):
    """Update only the four projection z_mm rows. Any failure vetoes all four."""
    start = time.monotonic()
    if log is None:
        log = lambda _: None
    E = sub["estimates"]
    out = copy.deepcopy(sub)
    cam,why = None,""
    try:
        check(col.state()["level"]=="L2","L2 required")
        nom = col.nominal()
        cam = _Camera(col,start,log)
        m = _Optics(nom,E)
        st = _Levers(E)
        st.calibrate(cam,m)
        rows = {}
        for l in ROWS:
            rows[l] = _position(l,m,cam,st,E)
            check(abs(rows[l][0]-nom[l]["z_mm"])<5.005,"as-built bounds")
        check(time.monotonic()-start<595.,"time")
        for l in ROWS:
            out["estimates"][l]["z_mm"] = rows[l]
    except Exception as ex:
        why = type(ex).__name__+": "+str(ex)
        out = copy.deepcopy(sub)
        log("projection guard: "+why)
    info = dict(n_acquire=cam.n if cam else 0, seconds=time.monotonic()-start,
                cost=cam.cost if cam else 0., guard_fired=bool(why), reason=why,
                rows={l+".z_mm":dict(old=list(E[l]["z_mm"]),
                                new=list(out["estimates"][l]["z_mm"])) for l in ROWS})
    return out,info
