# Joint specimen + aberration polish after the corrector (exp48/exp49). The entry's pair fits treat the specimen as
# noise, so its texture biases them and the result stalls near E ~2 (score ~96). Here one film phase map and the ten
# column coefficients are fit together to a +-40..120 nm defocus series by gradient descent through the Ronchigram
# forward model (the twin's: 200 kV, 45 mrad, 512 grid, bilinear 256 detector). The film starts flat every episode
# and is learned from that episode's images only.
# Measured: random films in our simulator, from the entry's own estimate, median E 1.84 -> 0.27 (12/12); stock twin
# seeds 1001-1100, all 100 vs the entry's mean 96.0. Ten extra images.
import numpy as np, torch, torch.nn.functional as Fn

_LAM, _N, _W, _AP = 0.025079, 512, 256, 45e-3
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_G = {}


def _grid():
    if not _G:
        dx = _LAM / (2 * max(0.065, _AP * 1.25))
        f = np.fft.fftfreq(_N, dx)
        kx, ky = np.meshgrid(f, f)
        A = np.clip((_AP / _LAM - np.hypot(kx, ky)) * _N * dx + 0.5, 0, 1)
        t = ((np.arange(_W) + 0.5) / _W * 2 - 1) * _AP * 1.08
        tx, ty = np.meshgrid(t, t)
        fx, fy = tx / _LAM * _N * dx, ty / _LAM * _N * dx
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - x0, fy - y0
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=_DEV)
        _G.update(A=T(A), tx=T(kx * _LAM, torch.float64), ty=T(ky * _LAM, torch.float64), mask=T(np.hypot(tx, ty) <= _AP),
                  idx=[T((y % _N) * _N + (x % _N), torch.int64) for x, y in ((x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1))],
                  wts=[T((1 - ax) * (1 - ay)), T(ax * (1 - ay)), T((1 - ax) * ay), T(ax * ay)])
    return _G


def _forward(g, c, obj, d_nm):
    # Ronchigram at defocus offset d_nm for cartesian coefficients c (A, measure.to_vec order)
    tx, ty = g["tx"], g["ty"]
    t2 = tx**2 + ty**2; th = torch.sqrt(t2); ph = torch.atan2(ty, tx)
    v = (0.5 * t2 * (c[0] + d_nm * 10 + c[1] * torch.cos(2 * ph) + c[2] * torch.sin(2 * ph))
         + th * t2 / 3 * (c[5] * torch.cos(3 * ph) + c[6] * torch.sin(3 * ph) + 3 * (c[3] * torch.cos(ph) + c[4] * torch.sin(ph)))
         + 0.25 * t2**2 * (c[7] + c[8] * torch.cos(4 * ph) + c[9] * torch.sin(4 * ph)))
    ch = 2 * np.pi / _LAM * v
    P = g["A"] * torch.polar(torch.ones_like(ch), -ch).to(torch.complex64)
    I = torch.fft.fft2(torch.fft.ifft2(P) * obj).abs().square().reshape(-1)
    return (sum(w * I[i] for i, w in zip(g["idx"], g["wts"])) * g["mask"]).reshape(_W, _W)


def joint_polish(image_at, knob, ds=(40, 60, 80, 100, 120), steps=300):
    # returns the column residual left with knob set; subtract it from knob. coefficients move in units of pi/4 at
    # 30 mrad each, so one learning rate fits all ten; the film settles for 30 steps before they move. A gain is fit
    # because the instrument's intensity scale is not the model's.
    g = _grid()
    data = [(s * d, torch.as_tensor(image_at(knob, s * d), dtype=torch.float32, device=_DEV)) for d in ds for s in (1, -1)]
    TU = torch.tensor([7, 7, 7, 116, 116, 348, 348, 15500, 15500, 15500], dtype=torch.float64, device=_DEV)
    u = torch.zeros(10, dtype=torch.float64, device=_DEV, requires_grad=True)
    lo = torch.zeros((1, 1, _N // 2, _N // 2), device=_DEV, requires_grad=True)
    lg = torch.zeros((), device=_DEV, requires_grad=True)
    scale = float(np.mean([y.mean().item() for _, y in data]))
    opt_c = torch.optim.Adam([u], lr=0.05); opt_o = torch.optim.Adam([lo, lg], lr=0.02)
    for it in range(steps):
        opt_c.zero_grad(); opt_o.zero_grad(); c = u * TU
        obj = torch.polar(torch.ones((_N, _N), device=_DEV), Fn.interpolate(lo, scale_factor=2, mode="bilinear", align_corners=False)[0, 0])
        loss = 0
        for d, y in data:
            I = _forward(g, c, obj, d).clamp_min(0)
            I = I / I.mean().detach() * scale * torch.exp(lg)
            loss = loss + ((I + 1e-6).sqrt() - y.clamp_min(0).sqrt()).square().mean()
        loss.backward()
        if it >= 30: opt_c.step()
        opt_o.step()
    return (u * TU).detach().cpu().numpy()
