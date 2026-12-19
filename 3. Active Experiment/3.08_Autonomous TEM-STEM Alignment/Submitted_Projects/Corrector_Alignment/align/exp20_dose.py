# exp18 loop with Poisson shot noise on every image (coarse stage too). dose n = mean counts per detector
# pixel inside the aperture (ronch mean is ~1, so image = Poisson(n * I) / n). 2048 grid, random films, draws 0-9
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L, sawada as S
from concurrent.futures import ProcessPoolExecutor

R.N = 2048
ap, dx = R.geometry(45)
D, DNM = 60, 5
NPIX = 44136   # detector pixels inside the 45 mrad aperture
TORCH = len(sys.argv) > 2 and sys.argv[2] == "torch"   # second arg "torch": images from ronchsim_torch on the GPU
if TORCH:
    import ronchsim_torch as RT
    RT.N = 2048

def episode(args):
    k, how, n = args
    rng = np.random.default_rng(2000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    nrng = np.random.default_rng(7000 + k)
    count = [0]
    def img(kn, dc=0):
        count[0] += 1
        a = (RT if TORCH else R).ronch(dict(M.to_ab(hid + kn), C1=M.to_ab(hid + kn)["C1"] + dc), phase=ph)
        if n is None:
            return a
        return (nrng.poisson(n * a) / n).astype(np.float32)
    knob = np.zeros(10)
    for rnd in range(4):
        t1, t2, w = M.match(img(knob, D), img(knob, D + DNM), half=24, up=50)
        c, u = M.fit_robust(t1, t2, DNM * 10, w); c[0] -= D * 10
        knob = knob - c
    Es = [R.phase_error(M.to_ab(hid + knob))]
    if how == "lupini":
        for r in range(6):
            d = (300, 350, 400)[r % 3]
            c, q = L.fit_global({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
            knob = knob - c
            Es.append(R.phase_error(M.to_ab(hid + knob)))
    else:
        for r in range(7):
            cs = [S.fit_pair(img(knob, d), img(knob, -d), d * 10)[0] for d in range(40, 131, 10)]
            knob = knob - np.median(cs, 0)
            Es.append(R.phase_error(M.to_ab(hid + knob)))
    return k, how, n, Es, R.by_term(M.to_ab(hid + knob)), count[0]

if __name__ == "__main__":
    hows = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lupini", "sawada"]
    doses = [None, 1000, 100, 20, 5]
    jobs = [(k, h, n) for h in hows for n in doses for k in range(10)]
    res = {}
    with ProcessPoolExecutor(11) as ex:
        for k, how, n, Es, bt, ni in ex.map(episode, jobs):
            res.setdefault((how, n), []).append((Es[-1], ni))
            print(f"{how:6s} n={n} draw {k}  E: " + " ".join(f"{e:5.1f}" for e in Es) + f"  {bt}", flush=True)
    print()
    for (how, n), v in res.items():
        e = [x[0] for x in v]; ni = v[0][1]
        sc = [R.score(x) for x in e]
        el = "noiseless" if n is None else f"{ni * n * NPIX:.1e} e"
        print(f"{how:6s} n={n}  images {ni}  total {el}  scores {sc}  mean {np.mean(sc):.1f}  aligned {sum(x <= 2.6 for x in e)}")
