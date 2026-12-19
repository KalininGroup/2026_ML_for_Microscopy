# torch/CUDA port of ronchsim.ronch, same API and output. Films, chi, scoring stay in ronchsim (numpy), so
# random films come from the same numpy rng and match the numpy sim draw for draw.
# Grid size is this module's N (set RT.N = 2048 for the big-box sim; R.N is not read after import).
import numpy as np, torch
import ronchsim as R

N = R.N
W = R.W
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_cache = {}


def _grid(ap_mrad):
    # aperture, k grid and detector sampling indices; built once per (N, ap)
    key = (N, ap_mrad)
    if key not in _cache:
        ap, dx = R.geometry(ap_mrad)
        f = np.fft.fftfreq(N, dx)
        kx, ky = np.meshgrid(f, f)
        A = np.clip((ap / R.LAM - np.hypot(kx, ky)) * N * dx + 0.5, 0, 1)
        thD = ap * 1.08
        t = ((np.arange(W) + 0.5) / W * 2 - 1) * thD
        tx, ty = np.meshgrid(t, t)
        fx, fy = tx / R.LAM * N * dx, ty / R.LAM * N * dx
        x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = fx - x0, fy - y0
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
        idx = [T((y % N) * N + (x % N), torch.int64) for x, y in
               ((x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1))]
        wts = [T((1 - ax) * (1 - ay)), T(ax * (1 - ay)), T((1 - ax) * ay), T(ax * ay)]
        _cache[key] = dict(A=T(A), tx=T(kx * R.LAM, torch.float64), ty=T(ky * R.LAM, torch.float64),
                           idx=idx, wts=wts, mask=T(np.hypot(tx, ty) <= ap))
    return _cache[key]


def _chi(tx, ty, ab):
    # chi on the GPU in float64: at 400 nm defocus chi reaches ~1e3 rad, float32 would lose ~1e-4 rad
    t2 = tx**2 + ty**2
    th = torch.sqrt(t2)
    ph = torch.atan2(ty, tx)
    d = np.pi / 180
    v = (0.5 * t2 * (ab["C1"] * 10 + ab["A1"] * 10 * torch.cos(2 * (ph - ab["A1a"] * d)))
         + th * t2 / 3 * (ab["A2"] * 10 * torch.cos(3 * (ph - ab["A2a"] * d)) + 3 * ab["B2"] * 10 * torch.cos(ph - ab["B2a"] * d))
         + 0.25 * t2**2 * (ab["C3"] * 1e4 + ab["A3"] * 1e4 * torch.cos(4 * (ph - ab["A3a"] * d))))
    return 2 * np.pi / R.LAM * v


def _obj(phase):
    # exp(i phase) on the GPU, kept for the last film seen: loops reuse one film for every image, and
    # torch.as_tensor(float64 array, dtype=float32, device=cuda) cost ~70 ms a call on the CPU (profiled),
    # 30x the whole GPU forward model at 2048
    global _last
    if _last[0] is not phase:
        a = torch.from_numpy(np.ascontiguousarray(phase, np.float32)).to(dev)
        _last = (phase, torch.polar(torch.ones_like(a), a))
    return _last[1]


_last = (None, None)


def ronch_batch(abs_, ap_mrad=45, phase=None):
    # list of ab dicts (e.g. several defoci) on one film -> (B, 256, 256) float32 numpy
    g = _grid(ap_mrad)
    if phase is None:
        phase = R.film(R.geometry(ap_mrad)[1])
    obj = _obj(phase)
    c = torch.stack([_chi(g["tx"], g["ty"], ab) for ab in abs_])
    probe = torch.fft.ifft2(g["A"] * torch.polar(torch.ones_like(c), -c).to(torch.complex64))
    I = torch.fft.fft2(probe * obj).abs().square().reshape(len(abs_), -1)
    out = sum(w * I[:, i] for i, w in zip(g["idx"], g["wts"])) * g["mask"]
    return out.cpu().numpy()


def ronch(ab, ap_mrad=45, phase=None):
    return ronch_batch([ab], ap_mrad, phase)[0]


def ronch_pc(ab, src, dC1, n=8, ap_mrad=45, phase=None, rng=None):
    # R.ronch_pc on the GPU: the n source-position / defocus samples go through as one batch. same rng draws
    # in the same order as the numpy version, so the two agree sample for sample
    rng = np.random.default_rng(0) if rng is None else rng
    g = _grid(ap_mrad)
    if phase is None:
        phase = R.film(R.geometry(ap_mrad)[1])
    obj = _obj(phase)
    # one sample at a time, phase wrapped in float64 before dropping to float32: batching all 8 in float64
    # took ~1 GB per process, and 7 workers on the 8 GB 3070 Ti paged GPU memory to RAM (exp26 first try:
    # no episode done in 44 min against ~5 min expected)
    I = 0
    for _ in range(n):
        x0, y0 = rng.normal(0, src, 2) if src > 0 else (0, 0)
        c = _chi(g["tx"], g["ty"], dict(ab, C1=ab["C1"] + (rng.normal(0, dC1) / 10 if dC1 > 0 else 0)))
        c = torch.remainder(c + 2 * np.pi / R.LAM * (g["tx"] * x0 + g["ty"] * y0), 2 * np.pi).to(torch.float32)
        probe = torch.fft.ifft2(g["A"] * torch.polar(torch.ones_like(c), -c))
        I = I + torch.fft.fft2(probe * obj).abs().square()
        del c, probe
    I = (I / n).reshape(-1)
    out = sum(w * I[i] for i, w in zip(g["idx"], g["wts"])) * g["mask"]
    return out.cpu().numpy()
