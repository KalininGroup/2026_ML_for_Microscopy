# exp45: the leaderboard corrector stops with B2 ~11 nm and A2 ~35 nm on every held-out twin seed (exp44), at
# the same offset on seeds 101 and 102. Is that bias the twin's one fixed film (banned to exploit, and it would
# not transfer to a real column) or a mismatch between our fit and the Ronchigram physics (a legitimate fix)?
# Same corrector, run on ronchsim with the twin's film (seed 99) and with fresh random films.
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, submission as SUB

class Fake:
    def __init__(s, hid, phase): s.hid, s.phase, s.k = hid, phase, dict(M.to_ab(np.zeros(10)))
    def set(s, defocus_nm=None, **kw): s.k["C1"] = defocus_nm
    def aberrations(s, A1, B2, A2, A3, Cs_um):
        s.k.update(A1=A1[0], A1a=A1[1], B2=B2[0], B2a=B2[1], A2=A2[0], A2a=A2[1], A3=A3[0], A3a=A3[1], C3=Cs_um)
    def acquire(s):
        ab = M.to_ab(M.to_vec(s.hid) + M.to_vec(s.k))
        return type("A", (), {"image": R.ronch(ab, phase=s.phase)})()

if __name__ == "__main__":
    ap, dx = R.geometry(45)
    for name in ("twin film", "random films"):
        res = []
        for k in range(6):
            rng = np.random.default_rng(300 + k)
            hid = draws.draw(rng)
            ph = R.film(dx) if name == "twin film" else R.film(dx, rng=rng)
            f = Fake(hid, ph); SUB.corrector(f, 60)
            r = M.to_vec(hid) + M.to_vec(f.k); res.append(r)
            ab = M.to_ab(r)
            print(f"  {name} draw {k}: E {R.phase_error(ab):5.2f}  B2 vec ({r[3]:6.0f},{r[4]:6.0f})  A2 vec ({r[5]:6.0f},{r[6]:6.0f}) A", flush=True)
        res = np.array(res)
        print(f"{name}: mean B2 ({res[:,3].mean():.0f},{res[:,4].mean():.0f})  A2 ({res[:,5].mean():.0f},{res[:,6].mean():.0f})  sd B2 {res[:,3:5].std(0).round(0)} A2 {res[:,5:7].std(0).round(0)}", flush=True)
