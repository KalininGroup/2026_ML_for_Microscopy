# exp33: probe-shift coarse stage against the defocus-step coarse stage under a smooth finite source.
# Geometric optics: detector angle th sees specimen point grad W(th) + p, p the probe position. Move the probe
# by s and the feature seen at th1 shows up at th2 with grad W(th1) - grad W(th2) = s: linear in the
# coefficients, like the defocus-step fit, but the signal is s itself (7-30 A) instead of d * th (~1.5 A at a
# 5 nm step), and a pure translation doesn't change the shadow's geometry, so s can be large.
# Source: 64 samples frozen per draw (exp32: the smooth, frame-to-frame identical blur a real gun gives).
# Shift by rolling the film a whole number of grid pixels (dx = 0.193 A).
# usage: python align/exp33_probe_shift.py SRCS ARMS     e.g. 0,1,2,5 step,s7,s20
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import ronchsim_torch as RT

R.N = RT.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5


def fit_shift(pairs, w_all=None):
    """pairs: list of (th1, th2, w, s) with s the probe shift (sx, sy) in A. Least squares for c (A),
    Huber-reweighted per patch like fit_robust."""
    A, b, w0 = [], [], []
    for th1, th2, w, s in pairs:
        G = M.grad(th1[:, 0], th1[:, 1]) - M.grad(th2[:, 0], th2[:, 1])
        A.append(np.concatenate([G[0], G[1]])); b.append(np.concatenate([np.full(len(th1), s[0]), np.full(len(th1), s[1])]))
        w0.append(np.concatenate([np.clip(w, 0, None)] * 2))
    A, b, w0 = np.concatenate(A), np.concatenate(b), np.concatenate(w0)
    u = np.ones(len(b))
    for _ in range(8):
        ww = np.sqrt(w0 * u)
        c, *_ = np.linalg.lstsq(A * ww[:, None], b * ww, rcond=None)
        r = np.abs(A @ c - b); sc = 1.4826 * np.median(r) + 1e-12
        u = np.minimum(1, 2 * sc / (r + 1e-12))
    return c


def episode(k, src, arm, n=5):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc=0.0, roll=(0, 0)):
        ab = dict(M.to_ab(hid + kn)); ab["C1"] += dc
        f = np.roll(ph, roll, axis=(0, 1)) if roll != (0, 0) else ph
        a = RT.ronch_pc(ab, src, 0, n=64, phase=f, rng=np.random.default_rng(9000 + k))
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10)
    Es = [R.phase_error(M.to_ab(hid))]
    for _ in range(4):
        if arm == "step":
            t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
            c, _ = M.fit_robust(t1, t2, DNM * 10, w)
        else:
            m = int(round(float(arm[1:]) / dx))
            a0 = img(knob, D)
            pairs = []
            # rolling the film by +m along an axis moves the specimen by +m dx: the probe sits at -m dx
            for roll, s in (((0, m), (-m * dx, 0.0)), ((m, 0), (0.0, -m * dx))):
                t1, t2, w = M.match(a0, img(knob, D, roll), half=24, up=50)
                pairs.append((t1, t2, w, s))
            c = fit_shift(pairs)
        c[0] -= D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return Es


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")]
    arms = sys.argv[2].split(",")
    nd = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    for src in srcs:
        for arm in arms:
            E = [episode(k, src, arm) for k in range(nd)]
            fin = [e[-1] for e in E]
            print(f"src {src} {arm:5s} median E start {np.median([e[0] for e in E]):6.1f} after coarse {np.median(fin):7.1f}  "
                  f"per round {np.round(np.median(E, 0), 1).tolist()}  {np.round(fin, 1).tolist()}", flush=True)
