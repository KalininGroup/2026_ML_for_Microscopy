# Lupini local CTF where more Thon rings are physical: ronchsim on a 2048 grid (395 A box instead of the
# twin's 99 A, which wraps the probe past about 110 nm). same film model and optics. error per component in
# tolerance units at zero and at 0.03 of full size, 10 films. args: grid size, then segment half sizes
import sys; sys.path.insert(0, "align")
import numpy as np, ronchsim as R, draws, measure as M, lupini as L
from concurrent.futures import ProcessPoolExecutor

R.N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
ap, dx = R.geometry(45)
SETS = {"+-150": [150, -150], "+-300": [300, -300], "+-400": [400, -400]}
HALF = {150: 32, 300: 48, 400: 48}

def one(k):
    rng = np.random.default_rng(500 + k)
    ph = R.film(dx, rng=rng)
    out = []
    for scale in (0, 0.03):
        hid = M.to_vec(draws.draw(rng, scale))
        ab = M.to_ab(hid)
        for name, Ds in SETS.items():
            ims = {d * 10: R.ronch(dict(ab, C1=ab["C1"] + d), phase=ph) for d in Ds}
            c, q = L.fit_global(ims, half=HALF[abs(Ds[0])], step=16)
            out.append((scale, name, (c - hid) / L.TU))
    return out

if __name__ == "__main__":
    print("grid", R.N, "box", round(R.N * dx, 1), "A")
    err = {}
    with ProcessPoolExecutor(10) as ex:
        for o in ex.map(one, range(10)):
            for scale, name, e in o:
                err.setdefault((scale, name), []).append(e)
    print("rms error, tolerance units:  C1   A1x  A1y  B2x  B2y  A2x  A2y  C3   A3x  A3y")
    for (scale, name), e in err.items():
        print(f"scale {scale:4} {name:6s}            " + " ".join(f"{x:4.2f}" for x in np.sqrt(np.mean(np.array(e)**2, 0))))
