"""What does bands.py say about patterns it was not made for? GaAs along [001] instead of [110], or [110] tilted beyond the 6 degrees of the search. 100 nm, star turned by a random angle.
python outside.py make ZONE NUMBER LEAST MOST SEED (zone 001 or 110, tilts in degrees; needs abtem) -> outputs/1.28/outside_SEED.npz, then python outside.py read SEED -> results/outside_SEED_log.txt"""
import sys
import numpy as np
A0, N = 5.653, 576; DOUBLE = [[(0, 0, "Ga"), (.5, .5, "Ga"), (.25, .25, "As"), (.75, .75, "As")], [(0, .5, "Ga"), (.5, 0, "Ga"), (.25, .75, "As"), (.75, .25, "As")]]      # along [001]: two double layers of the cell, a/2 apart


def make(zone, n, lo, hi, seed, runs=4, copies=20):
    import ase, abtem, simulate as S
    from abtem.core.energy import energy2sigma
    S.SIG = energy2sigma(S.KV); rng = np.random.default_rng(seed); r = np.sqrt(lo ** 2 + (hi ** 2 - lo ** 2) * rng.random(n)); a = rng.random(n) * 2 * np.pi; tilts = np.c_[r * np.cos(a), r * np.sin(a)]; turn = rng.random(n) * np.pi; g = np.random.default_rng(seed); out = []
    if zone == "110": T, L = S.layers(g, pool=copies)
    else:
        S.CX = S.CY = A0; L = (5 * A0, 5 * A0); T = [[], []]
        for lay, t in zip(DOUBLE, T):
            for _ in range(copies):
                p = np.array([((i + x) * A0, (j + y) * A0, 1.) for i in range(5) for j in range(5) for x, y, _ in lay]); p[:, :2] += g.normal(0, S.U, (len(p), 2)); atoms = ase.Atoms([e for _ in range(25) for *_, e in lay], p, cell=(*L, 2.), pbc=True)
                t.append(np.exp(1j * S.SIG * abtem.Potential(atoms, gpts=(N, N), slice_thickness=2., projection="infinite", parametrization="kirkland").build(lazy=False).array.sum(0)).astype(np.complex64))
    for k, (t, w) in enumerate(zip(tilts, turn)):
        c, s = np.cos(w), np.sin(w); own = np.array([c * t[0] + s * t[1], -s * t[0] + c * t[1]]); out.append(S.camera(S.pattern(T, L, np.radians(own), np.random.default_rng((seed, k)), runs), L, S.BEAM, w).astype(np.float32))
    np.savez("../../outputs/1.28/outside_%d.npz" % seed, img=np.array(out), tilt=tilts, turn=turn)


def read(seed):
    from bands import solve, accepted, rough, SCALE; from check import noisy; from far import turn
    Z = np.load("../../outputs/1.28/outside_%d.npz" % seed); out = open("results/outside_%d_log.txt" % seed, "w")
    for k, (g, t) in enumerate(zip(Z["img"], Z["tilt"])):
        q = solve(noisy(g, 9000 + k)); p = (q["pole"] - q["beam"]) / SCALE; w = "ACCEPTED" if accepted(q) else "rough move" if rough(q) else "no answer"
        l = "true tilt %s: %s" % (np.round(t, 2).tolist(), w) + ("" if w == "no answer" else ", read %s, %d bands, direction %.0f deg off, tilt left %.2f of %.2f deg" % (np.round(p, 2).tolist(), len(q["bands"]), turn(p, t), np.hypot(*(p - t)), np.hypot(*t))); print(l, flush=True); out.write(l + "\n")


if __name__ == "__main__": make(sys.argv[2], int(sys.argv[3]), *(float(v) for v in sys.argv[4:6]), int(sys.argv[6])) if sys.argv[1] == "make" else read(int(sys.argv[2]))
