# exp48: joint specimen + aberration fit, proof of concept in our simulator (random films only, never the twin).
# The leaderboard entry stops near E ~ 2 (score ~96) because its fits treat the specimen as noise: the film's
# own texture biases each pair fit, and more images do not average it away (60 images 91.8 vs 28 images 96.2 on
# held-out twin seeds). Here the film is an unknown too: one phase map and one set of 10 coefficients are fit to
# a whole defocus series at once, by gradient descent through the forward model (ronchsim_torch's physics).
# Start: the true aberrations plus a residual scaled to a chosen E (what the entry hands over). The film is
# parameterized on a 4x coarser grid (0.76 A pixels; the films have ~3 A features), which keeps the unknowns
# (262k) below the measurements (10 images x 65k pixels).
# usage: python align/exp48_joint.py NDRAWS E0 [STEPS]
import sys; sys.path.insert(0, "align")
import numpy as np, torch, torch.nn.functional as Fn
import ronchsim as R, draws, measure as M
import ronchsim_torch as RT

R.N = RT.N = 2048
AP = 45
ap, dx = R.geometry(AP)
dev = RT.dev
import os
# DS: defoci (nm) for the joint fit, each at + and -; default the entry's Sawada set, 10 images
DS = [int(x) for x in os.environ.get("DS", "40,60,80,100,120").split(",")]
DOSE = 5                              # counts per detector pixel, as the entry's images
UP = 4                                # film grid coarsening
import os
# SRC: source sd (A) for the simulated data only; the fit's model stays coherent, so this tests model mismatch
SRC = float(os.environ.get("SRC", 0))
# MSRC: source sd (A) the fit's own model assumes (8 probe positions); 0 = coherent model
MSRC = float(os.environ.get("MSRC", 0))


def chi_cart(g, c):
    # chi from cartesian coefficients c (10,) in A, as measure.to_vec; differentiable in c
    tx, ty = g["tx"], g["ty"]
    t2 = tx**2 + ty**2; th = torch.sqrt(t2); ph = torch.atan2(ty, tx)
    v = (0.5 * t2 * (c[0] + c[1] * torch.cos(2 * ph) + c[2] * torch.sin(2 * ph))
         + th * t2 / 3 * (c[5] * torch.cos(3 * ph) + c[6] * torch.sin(3 * ph) + 3 * (c[3] * torch.cos(ph) + c[4] * torch.sin(ph)))
         + 0.25 * t2**2 * (c[7] + c[8] * torch.cos(4 * ph) + c[9] * torch.sin(4 * ph)))
    return 2 * np.pi / R.LAM * v


def _offs():
    n, ga = 8, np.pi * (3 - np.sqrt(5))
    r = np.sqrt(-2 * np.log(1 - (np.arange(n) + 0.5) / n)); t = ga * np.arange(n)
    r = r * MSRC / np.sqrt((r**2).mean() / 2)
    return list(zip(r * np.cos(t), r * np.sin(t)))


def forward(g, c, obj, d_nm):
    # Ronchigram (256x256) at defocus offset d_nm for coefficients c and complex object obj
    cc = c.clone(); cc = cc + torch.nn.functional.one_hot(torch.tensor(0, device=dev), 10).to(c) * d_nm * 10
    ch = chi_cart(g, cc)
    P = g["A"] * torch.polar(torch.ones_like(ch), -ch).to(torch.complex64)
    if MSRC > 0:
        # a finite source is an incoherent sum over probe positions; 8 fixed offsets at the Gaussian's radial
        # quantiles (sunflower), each a phase ramp in the aperture plane
        I = 0
        for sx, sy in _offs():
            ramp = torch.polar(torch.ones_like(g["tx"]), -2 * np.pi * (g["tx"] * sx + g["ty"] * sy) / R.LAM).to(torch.complex64)
            I = I + torch.fft.fft2(torch.fft.ifft2(P * ramp) * obj).abs().square().reshape(-1)
        I = I / 8
    else:
        I = torch.fft.fft2(torch.fft.ifft2(P) * obj).abs().square().reshape(-1)
    return (sum(w * I[i] for i, w in zip(g["idx"], g["wts"])) * g["mask"]).reshape(256, 256)


def scaled_residual(rng, E0):
    # a draw's shape, scaled so that its phase error is E0
    v = M.to_vec(draws.draw(rng))
    lo, hi = 0.0, 1.0
    for _ in range(40):
        s = (lo + hi) / 2
        (lo, hi) = (s, hi) if R.phase_error(M.to_ab(s * v)) < E0 else (lo, s)
    return s * v


def entry_start(hid, ph, nrng):
    # the column estimate our own pipeline hands over on this film: exp26's loop (probe-shift coarse stage, 4
    # rounds at 60 nm, then 6 per-segment Lupini rounds at 300/350/400 nm), coherent images at DOSE counts/px.
    # Its error is film-correlated, unlike scaled_residual's random one. Returns -knob (the column it believes in).
    import lupini as L
    def img(kn, dc=0):
        ab = M.to_ab(hid + kn); ab["C1"] += dc
        I = RT.ronch_pc(ab, SRC, 0, phase=ph, rng=nrng) if SRC > 0 else RT.ronch(ab, phase=ph)
        return (nrng.poisson(DOSE * np.clip(I, 0, None)) / DOSE).astype(np.float32)
    knob = np.zeros(10)
    for _ in range(4):
        t1, t2, w = M.match(img(knob, 60), img(knob, 65), half=24, up=50)
        c, _ = M.fit_robust(t1, t2, 50, w); c[0] -= 600
        knob = knob - c
    for r in range(6):
        d = (300, 350, 400)[r % 3]
        knob = knob - L.fit({d * 10: img(knob, d), -d * 10: img(knob, -d)}, half=48, step=16)
    return -knob


def episode(k, E0, steps):
    rng = np.random.default_rng(4000 + k)
    hid = M.to_vec(draws.draw(rng)); ph = R.film(dx, rng=rng)
    if E0 > 0:
        start = hid + scaled_residual(rng, E0)    # our estimate of the column, off by a residual of size E0
    else:
        start = entry_start(hid, ph, np.random.default_rng(8000 + k))  # E0 0: start where our pipeline stops
    g = RT._grid(AP)
    nrng = np.random.default_rng(9000 + k)
    obj_true = RT._obj(ph)
    with torch.no_grad():
        data = []
        for d in DS:
            for s in (1, -1):
                if SRC > 0:
                    ab = M.to_ab(hid); ab["C1"] += s * d
                    I = RT.ronch_pc(ab, SRC, 0, phase=ph, rng=nrng)
                else:
                    I = forward(g, torch.tensor(hid, dtype=torch.float64, device=dev), obj_true, s * d).cpu().numpy()
                data.append((s * d, torch.as_tensor(nrng.poisson(DOSE * np.clip(I, 0, None)) / DOSE, dtype=torch.float32, device=dev)))
    # coefficients move in units of one pi/4 at 30 mrad each (lupini.TU), so one learning rate fits all ten
    TU = torch.tensor([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500], dtype=torch.float64, device=dev)
    c0 = torch.tensor(start, dtype=torch.float64, device=dev)
    u = torch.zeros(10, dtype=torch.float64, device=dev, requires_grad=True)
    lo = torch.zeros((1, 1, RT.N // UP, RT.N // UP), device=dev, requires_grad=True)
    opt_c = torch.optim.Adam([u], lr=0.05)
    opt_o = torch.optim.Adam([lo], lr=0.02)
    E = lambda v: R.phase_error(M.to_ab(v.detach().cpu().numpy() - hid))
    c = c0 + u * TU
    Es = [E(c)]
    for it in range(steps):
        opt_c.zero_grad(); opt_o.zero_grad(); c = c0 + u * TU
        obj = torch.polar(torch.ones((RT.N, RT.N), device=dev), Fn.interpolate(lo, scale_factor=UP, mode="bilinear", align_corners=False)[0, 0])
        loss = 0
        for d, y in data:
            # amplitude loss: Poisson-like weighting without the log
            loss = loss + ((forward(g, c, obj, d).clamp_min(0) + 1e-6).sqrt() - y.sqrt()).square().mean()
        loss.backward()
        if it >= 30: opt_c.step()         # let the film settle before moving the column estimate
        opt_o.step()
        if (it + 1) % 50 == 0:
            Es.append(E(c0 + u * TU))
            print(f"  draw {k} step {it + 1}: loss {loss.item():.5f}  E {Es[-1]:.2f}", flush=True)
    if os.environ.get("FIG"):  # true and learned film, one image, E per 50 steps: the summary's method figure
        np.savez(os.environ["FIG"], film=ph, learned=lo.detach().cpu().numpy()[0, 0], image=data[0][1].cpu().numpy(),
                 d=data[0][0], E=np.array(Es))
    return Es


if __name__ == "__main__":
    nd, E0 = int(sys.argv[1]), float(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    res = [episode(k, E0, steps) for k in range(nd)]
    first = [r[0] for r in res]; last = [r[-1] for r in res]
    print(f"E0 {E0} src {SRC} model src {MSRC} defoci {DS}: start median {np.median(first):.2f}  after joint fit median {np.median(last):.2f}  "
          f"improved {sum(b < a for a, b in zip(first, last))}/{nd}  final {np.round(last, 2).tolist()}", flush=True)
