# exp39: end to end from raw random draws under a finite source: probe-shift coarse stage (exp36 schedule,
# 15 Ronchigrams, 64 frozen source samples, 5 counts/px) then the parallax fine stage (exp38, 3 rounds of a
# 64x64 scan, 320 counts per 8x8 bin). One film for both, with 3 A features (exp38: the twin's 0.75 A film
# aliases at a 0.97 A scan step). Compare: exp36, same draws, Ronchigram loop: 1 of 12 aligned at 1 A, 0 at 2 A.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M
import ronchsim_torch as RT
from exp33_probe_shift import fit_shift
import exp38_parallax_sim as P

ap, dx = R.geometry(45)


def scan_round(hid, knob, ph, src, nrng, sign, st):
    """One parallax measurement at scan step st grid px; returns the corrected knob."""
    P.ST, P.STEP = st, st * dx
    ab = dict(M.to_ab(hid + knob)); ab["C1"] += P.D
    d4 = P.scan4d(ab, ph)
    if src:
        d4 = P.gaussian_filter(d4, (src / P.STEP, src / P.STEP, 0, 0), mode="nearest")
    d4 = nrng.poisson(d4 / d4.mean() * 320).astype(np.float32)
    c, _ = P.measure(d4, sign); c[0] -= P.D * 10
    return knob - c


def episode(k, src, sign, rounds=3, coarse="shift"):
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = P.film(rng)
    nrng = np.random.default_rng(7000 + k)
    def img(kn, dc, roll=(0, 0)):
        ab = dict(M.to_ab(hid + kn)); ab["C1"] += dc
        f = np.roll(ph, roll, axis=(0, 1)) if roll != (0, 0) else ph
        a = RT.ronch_pc(ab, src, 0, n=64, phase=f, rng=np.random.default_rng(9000 + k))
        return (nrng.poisson(5 * a) / 5).astype(np.float32)
    knob = np.zeros(10); Es = [R.phase_error(M.to_ab(hid))]
    for Dc in ((60, 60, 60, 150, 150) if coarse == "shift" else ()):
        m = max(2, int(round(1.5 * Dc / 60 / dx)))
        a0 = img(knob, Dc); pairs = []
        for roll, s in (((0, m), (-m * dx, 0.0)), ((m, 0), (0.0, -m * dx))):
            t1, t2, w = M.match(a0, img(knob, Dc, roll), half=24, up=50)
            pairs.append((t1, t2, w, s))
        c = fit_shift(pairs); c[0] -= Dc * 10
        knob = knob - c
    if coarse == "scan":
        # coarse scan: 20 grid px = 3.9 A steps, a 250 A field, so the shifts of a raw draw fit inside
        for _ in range(2):
            knob = scan_round(hid, knob, ph, src, nrng, sign, 20)
    Es.append(R.phase_error(M.to_ab(hid + knob)))
    P.ST, P.STEP = 5, 5 * dx
    for _ in range(rounds):
        ab = dict(M.to_ab(hid + knob)); ab["C1"] += P.D
        d4 = P.gaussian_filter(P.scan4d(ab, ph), (src / P.STEP, src / P.STEP, 0, 0), mode="nearest") if src else P.scan4d(ab, ph)
        d4 = nrng.poisson(d4 / d4.mean() * 320).astype(np.float32)
        c, _ = P.measure(d4, sign); c[0] -= P.D * 10
        knob = knob - c
        Es.append(R.phase_error(M.to_ab(hid + knob)))
    return Es


if __name__ == "__main__":
    srcs = [float(s) for s in sys.argv[1].split(",")]; nd = int(sys.argv[2])
    coarse = sys.argv[3] if len(sys.argv) > 3 else "shift"
    for src in srcs:
        E = np.array([episode(k, src, 1, coarse=coarse) for k in range(nd)])
        print(f"coarse {coarse} src {src}: median E start/coarse/fine rounds {np.round(np.median(E, 0), 2).tolist()}  final {np.round(E[:, -1], 2).tolist()}  "
              f"aligned {int((E[:, -1] <= 2.6).sum())}/{nd}", flush=True)
