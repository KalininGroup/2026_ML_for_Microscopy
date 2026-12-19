"""Slow pure-Python fallback for the contact-mode kernel (used only when no C compiler is available). Same equations as c/contact_kernel.c.
Differences: (1) random numbers come from numpy, so runs with sensor noise differ in the noise values (not in statistics); (2) the time step is coarsened to
at least pixel time / 200 to keep the run time bearable, so results differ slightly from the C kernel at the default 2 us step (see tests/test_package.py for the measured size).
Intended for small scans (for example 32 x 8 pixels)."""
import math, warnings
import numpy as np
_WARNED = [False]

def dilate(h, ds, R):
    """Grey-scale dilation by a sphere(R) + 70-degree cone tip (the apex-height envelope), same definition as the C kernel."""
    ny, nx = h.shape; H = float(h.max()-h.min()); a70 = 1.2217304763960306; ucut = 0.94*R; dcut = R*(1-math.cos(a70)); sl = math.tan(a70)
    dd = min(H, dcut); rmax = math.sqrt(max(R*R-(R-dd)**2, 0.0))
    if H > dcut: rmax = ucut+(H-dcut)/sl
    w = int(math.ceil(rmax/ds))+1; hp = np.pad(h, w, mode="edge"); out = np.full_like(h, -1e300)
    for a in range(-w, w+1):
        for b in range(-w, w+1):
            u = math.hypot(a, b)*ds; depth = R-math.sqrt(R*R-u*u) if u <= ucut else dcut+(u-ucut)*sl
            np.maximum(out, hp[w+a:w+a+ny, w+b:w+b+nx]-depth, out=out)
    return out

def _interp2(h, nx, ny, ds, pad, x, y):
    gx = (x+pad)/ds; gy = (y+pad)/ds
    gx = min(max(gx, 0.0), nx-1.001); gy = min(max(gy, 0.0), ny-1.001); i = int(gx); j = int(gy); fx = gx-i; fy = gy-j
    return (1-fy)*((1-fx)*h[j, i]+fx*h[j, i+1])+fy*((1-fx)*h[j+1, i]+fx*h[j+1, i+1])

def run_frame(P, nx, ny, hs, dtab, out, st):
    """P as in c/contact_kernel.c run_frame. hs: 2-D envelope; dtab: Hertz table; out: six (ny, nx) arrays (z_tr, z_rt, e_tr, e_rt, f_tr, f_rt); st: 2 floats."""
    if not _WARNED[0]:
        warnings.warn("afm_twin: no compiled kernel, using the slow pure-Python contact fallback (time step coarsened, noise values differ).", RuntimeWarning); _WARNED[0] = True
    L, v, dt, tau_c, d_sp, Ki, Kp, wz, zeta, tau_d = P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9]
    sd, sz, tn, vx, vy, vz, tau_th, t0, pad, ds, c0, dc, ks = P[10], P[11], P[12], P[13], P[14], P[15], P[16], P[17], P[18], P[19], P[20], P[21], P[22]
    rng = np.random.default_rng(int(P[23])); line_skip = P[24]; nys, nxs = hs.shape; nt = len(dtab)
    pw = L/nx; Tpix = pw/v; nsub = max(2, int(math.ceil(Tpix/max(dt, Tpix/200.0)))); h = Tpix/nsub
    alpha = 1-math.exp(-h/tau_c); an = math.exp(-h/tn); bn = math.sqrt(1-an*an); nd = max(0, int(round(tau_d/h))); nb = nd+1
    def tab(c):
        if c <= c0: return 0.0
        g = (c-c0)/dc; i = int(g)
        if i >= nt-1: return dtab[nt-1]+(dtab[nt-1]-dtab[nt-2])/dc*(c-(c0+(nt-1)*dc))
        f = g-i; return dtab[i]*(1-f)+dtab[i+1]*f
    lo, hi = c0, c0+(nt-1)*dc
    for _ in range(80):
        m = 0.5*(lo+hi)
        if tab(m) < d_sp: lo = m
        else: hi = m
    csp = 0.5*(lo+hi); fmax = -1e300; tline0 = 0.0; nzn = 0.0; z_tr, z_rt, e_tr, e_rt, f_tr, f_rt = out
    for j in range(ny):
        y = (j+0.5)*L/ny; kd0 = (tau_th*math.exp(-t0/tau_th)*(1-math.exp(-tline0/tau_th))) if tau_th > 0 else tline0
        z = _interp2(hs, nxs, nys, ds, pad, 0.5*pw+vx*kd0, y+vy*kd0)+vz*kd0-csp; zv = 0.0; integ = z; d = d_sp; buf = [z]*nb; bi = 0
        for direction in (0, 1):
            tl = tline0+direction*(L/v)
            for ip in range(nx):
                ix = ip if direction == 0 else nx-1-ip; xa = ix*pw; xb = (ix+1)*pw; fpk = -1e300; zrec = erec = 0.0
                for s in range(nsub):
                    fr = (s+0.5)/nsub; x = xa+fr*pw if direction == 0 else xb-fr*pw; t = tl+(ip+fr)*Tpix
                    kdec = (tau_th*math.exp(-t0/tau_th)*(1-math.exp(-t/tau_th))) if tau_th > 0 else t
                    surf = _interp2(hs, nxs, nys, ds, pad, x+vx*kdec, y+vy*kdec)+vz*kdec; c = surf-z; de = tab(c); d += (de-d)*alpha
                    nzn = nzn*an+bn*rng.standard_normal(); e = d+sd*nzn-d_sp; integ += Ki*e*h; u = Kp*e+integ
                    buf[bi] = u; bi += 1
                    if bi >= nb: bi = 0
                    ud = buf[bi]
                    if wz*h > 0.3: zv = (ud-z)/h; z = ud
                    else: za = wz*wz*(ud-z)-2*zeta*wz*zv; zv += za*h; z += zv*h
                    F = ks*d; fpk = max(fpk, F); fmax = max(fmax, F)
                    if s == nsub//2: zrec = z; erec = e
                zo = zrec+sz*rng.standard_normal()
                if direction == 0: z_tr[j, ix] = zo; e_tr[j, ix] = erec; f_tr[j, ix] = fpk
                else: z_rt[j, ix] = zo; e_rt[j, ix] = erec; f_rt[j, ix] = fpk
        tline0 += line_skip
    st[0] = fmax; st[1] = z
