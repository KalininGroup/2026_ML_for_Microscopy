# exp49: the submitted entry on the stock twin, then a joint specimen + aberration fit (exp48's method) on 10 more
# images, applied once, scored with the twin's own score(). Compared against the entry alone on the same seeds
# (results/fixed/tower/lb_s*.txt). The film is fit from scratch each episode from that episode's own images: nothing
# is carried between seeds, and the twin's film (ronchsim.film's default seed) is never used.
# usage: exp49_twin_polish.py a-b
import sys, os
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
os.environ["TEMVIEW_ROOT"] = "vendor/TEM-view"
import numpy as np, torch, torch.nn.functional as Fn
import temview_kit as tk, submission as SUB
import ronchsim as R, ronchsim_torch as RT

# the twin renders on 512 (ronchsim's default copies it); the films' 0.75 A blur is ~4 px there, so a 2x coarser
# film grid keeps the detail
R.N = RT.N = 512
UP = 2
DS = [int(x) for x in os.environ.get("DS", "40,60,80,100,120").split(",")]
STEPS = int(os.environ.get("STEPS", 300))
import exp48_joint as J   # chi_cart, forward; its module-level R.N=2048 is reset below
R.N = RT.N = 512
dev = RT.dev


def entry(tem, budget):
    # SUB.corrector, returning the knob it leaves set
    def image_at(k, dc=0):
        SUB.set_knob(tem, k, dc)
        return np.asarray(tem.acquire().image, dtype=float)
    knob = np.zeros(10)
    for _ in range(4):
        t1, t2, w = SUB.match(image_at(knob, SUB.D), image_at(knob, SUB.D + SUB.DNM), half=24, up=50)
        c, _ = SUB.fit_robust(t1, t2, SUB.DNM * 10, w); c[0] -= SUB.D * 10
        knob = knob - c
    used = 8
    while used + 2 * len(SUB.DS) <= budget - 1:
        cs = [SUB.fit_pair(image_at(knob, d), image_at(knob, -d), d * 10)[0] for d in SUB.DS]
        used += 2 * len(SUB.DS)
        knob = knob - np.median(cs, 0)
    return knob, image_at


def polish(knob, image_at):
    # the column residual c (what is left with knob set) and the film, fit together to a +-DS defocus series; the
    # entry believes c = 0, so that is the start. A gain is fit too: the twin's image scale is not our simulator's.
    g = RT._grid(45)
    data = [(s * d, torch.as_tensor(image_at(knob, s * d), dtype=torch.float32, device=dev)) for d in DS for s in (1, -1)]
    TU = torch.tensor([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500], dtype=torch.float64, device=dev)
    u = torch.zeros(10, dtype=torch.float64, device=dev, requires_grad=True)
    lo = torch.zeros((1, 1, RT.N // UP, RT.N // UP), device=dev, requires_grad=True)
    lg = torch.zeros((), device=dev, requires_grad=True)
    scale = float(np.mean([y.mean().item() for _, y in data]))
    opt_c = torch.optim.Adam([u], lr=0.05); opt_o = torch.optim.Adam([lo, lg], lr=0.02)
    for it in range(STEPS):
        opt_c.zero_grad(); opt_o.zero_grad(); c = u * TU
        obj = torch.polar(torch.ones((RT.N, RT.N), device=dev), Fn.interpolate(lo, scale_factor=UP, mode="bilinear", align_corners=False)[0, 0])
        loss = 0
        for d, y in data:
            I = J.forward(g, c, obj, d).clamp_min(0)
            I = I / I.mean().detach() * scale * torch.exp(lg)
            loss = loss + ((I + 1e-6).sqrt() - y.clamp_min(0).sqrt()).square().mean()
        loss.backward()
        if it >= 30: opt_c.step()
        opt_o.step()
    return (u * TU).detach().cpu().numpy()


a, b = map(int, sys.argv[1].split("-"))
m = tk.connect()
for s in range(a, b + 1):
    m.set(kV=200); info = m.challenge("corrector-ronch", seed=s)
    budget = info.get("budget", 150)
    tem = tk.Sealed(m, budget=budget)
    knob, image_at = entry(tem, min(budget, SUB.IMAGES))
    c = polish(knob, image_at)
    SUB.set_knob(tem, knob - c)
    r = m.score(); m.end_challenge()
    print(f"polish seed {s}: score {r['score']:3d} success {r['success']}  correction {np.round(c, 1).tolist()}", flush=True)
