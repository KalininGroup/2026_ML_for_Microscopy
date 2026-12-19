"""One frequency held out. Each value in scans is a (force matrix, settings) pair."""

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch import nn

from . import spectral
from .metrics import errors, passed

device = "cpu"


def bases(m, factor=1.0):
    n = m["n"]
    z = m["z"]
    hz = m["hz"]
    d = (z.max() - z) * m["k"] / m["setpoint"]
    freq = np.arange(n // 2 + 1) * hz
    ratio = freq / (1000 * m["f0"] * factor)
    H = 1 / (1 - ratio**2 + 1j * ratio / m["Q"])

    def filter_(v, h):
        return np.fft.irfft(np.fft.rfft(v) * h, n)

    elastic = []
    memory = []
    ring = []
    for width in [1, 3, 8]:
        b = np.maximum(1 - d / width, 0) ** 1.5
        elastic.append(b)
        for tau in [0.3, 2.0, 10.0]:
            s = 2j * np.pi * freq * tau * 1e-6
            memory.append(filter_(b, s / (1 + s)))
        for v in [b, *memory[-3:]]:
            ring.append(filter_(v, H))
    # Same nominal normalization across frequencies, preserving relative gains.
    E = np.array(elastic).T
    M = np.array(memory).T
    R = np.array(ring).T
    return {
        "hertz": E,
        "relaxation": np.c_[E, M],
        "probe": R[:, ::4],
        "combined": np.c_[E, M, R],
    }


def phase_map(x, n):
    return CubicSpline(
        np.arange(len(x) + 1) / len(x), np.r_[x, x[0]], bc_type="periodic"
    )(np.arange(n) / n)


def profile(train, m):
    n = m["n"]
    f = m["h"]
    near = min(train, key=lambda s: abs(train[s][1]["h"] - f))
    mapped = [phase_map(y, n) for y, u in train.values()]
    yield "nearest", phase_map(train[near][0], n)
    yield "pooled", np.mean(mapped, axis=0)
    h = np.array([u["h"] for y, u in train.values()])
    X = np.c_[np.ones(len(h)), (h - f) / 20]
    yield "frequency_line", np.linalg.lstsq(X, np.array(mapped), rcond=None)[0][0]
    for shape, B in bases(m).items():
        pairs = []
        for y, u in train.values():
            A = np.c_[np.ones(len(y)), bases(u)[shape]]
            pairs.append((A / np.sqrt(len(y)), y / np.sqrt(len(y))))
        A = np.vstack([a for a, b in pairs])
        y = np.concatenate([b for a, b in pairs])
        P = np.eye(A.shape[1]) * 0.003 * len(train)
        P[0, 0] = 0
        yield shape, np.c_[np.ones(n), B] @ np.linalg.solve(A.T @ A + P, A.T @ y)


def valid(x):
    return np.isfinite(x).all(1)


def power(m, p):
    c = np.fft.irfft(spectral.power(m["n"], m["h"], m["f0"], p), m["n"])
    c -= c.mean()
    return c[(np.arange(len(c))[:, None] - np.arange(len(c))) % len(c)] / c[0]


def cond(C, a, q):
    K = C[np.ix_(a, a)]
    w = np.linalg.solve(K, C[np.ix_(a, q)])
    v = np.linalg.solve(K, np.ones(len(a)))
    return w + np.outer(v / v.sum(), 1 - w.sum(0))


def matrices(m, a, params):
    n = m["n"]
    q = np.setdiff1d(np.arange(n), a)
    smooth, band = params
    C = power(m, band)
    B = {
        "cubic": CubicSpline(
            np.r_[a, a[0] + n],
            np.vstack([np.eye(len(a)), np.eye(len(a))[0]]),
            bc_type="periodic",
        )(q).T,
        "smooth": cond(power(m, smooth), a, q),
        "band": cond(C, a, q),
    }
    for label, M in bases(m).items():
        kernel = M @ M.T
        B[label] = cond(C + kernel / np.diag(kernel).mean(), a, q)
    return B


def design(m, a, B):
    # Both networks see the same local readings and phase. Physical inputs use
    # calibrated free motion, the probe frequency and the contact predictor.
    n = m["n"]
    q = np.setdiff1d(np.arange(n), a)
    loc = ((q[:, None] + np.arange(-7, 8, 2)) % n) // 2
    theta = 2 * np.pi * q / n
    z = m["z"]
    b = bases(m)
    g = np.stack([np.cos(theta), np.sin(theta), np.full(len(q), m["h"] / 80)], 1)
    fields = np.c_[
        z[q] / 100, b["hertz"][q, 1], b["relaxation"][q, 7], b["probe"][q, 1]
    ]
    return loc, g, fields


def inputs(x, design, B, physical):
    loc, g, fields = design
    base = x @ B["smooth"]
    extra = (
        np.stack([x @ B[k] - base for k in ("band", "combined")], 2)
        if physical
        else np.zeros((*base.shape, 2))
    )
    f = np.c_[g, fields if physical else fields * 0]
    X = np.concatenate(
        [
            x[:, loc] - base[:, :, None],
            extra,
            np.broadcast_to(f, (*base.shape, f.shape[1])),
        ],
        2,
    )
    return base, torch.from_numpy(X.astype("f"))


def fit(src, params, physical, seed, steps=600):
    torch.manual_seed(seed)
    rows = []
    for name in src:
        x, m = src[name]
        ids = np.random.default_rng(764).choice(np.flatnonzero(valid(x)), 1024, False)
        v = x[ids].astype(float)
        for start in [0, 1]:
            a = np.arange(start, m["n"], 2)
            q = np.arange(1 - start, m["n"], 2)
            B = matrices(m, a, params)
            base, X = inputs(v[:, a], design(m, a, B), B, physical)
            rows.append(
                torch.cat(
                    [X, torch.tensor((v[:, q] - base).astype("f"))[:, :, None]], 2
                ).flatten(0, 1)
            )
    data = torch.cat(rows)
    net = nn.Sequential(
        nn.Linear(data.shape[1] - 1, 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    batches = torch.randint(len(data), (steps, 2048)).to(device)
    data = data.to(device)
    for step in range(steps):
        if step == 450:
            opt.param_groups[0]["lr"] = 0.0005
        batch = data[batches[step]]
        loss = (net(batch[:, :-1])[:, 0] - batch[:, -1]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return net.cpu().eval()


def infer(X, nets):
    with torch.no_grad():
        return np.mean([net(X).numpy()[:, :, 0] for net in nets], axis=0)


def held_out(scans, target, steps=600, seeds=(114, 217)):
    """Evaluate both alternating offsets. Each curve contributes two trials."""
    src = {f: v for f, v in scans.items() if f != target}
    x, m = scans[target]
    if any(u["h"] == m["h"] for _, u in src.values()):
        raise ValueError("Target frequency in training")
    params = spectral.tune([(y, u["h"], u["f0"]) for y, u in src.values()])
    nets = {
        k: [fit(src, params, k, seed, steps) for seed in seeds] for k in [False, True]
    }
    total = {}
    for off in (0, 1):
        a = np.arange(off, m["n"], 2)
        q = np.arange(1 - off, m["n"], 2)
        B = matrices(m, a, params)
        geo = design(m, a, B)
        for y in np.array_split(x[valid(x)].astype(float), max(1, len(x) // 2048)):
            obs = y[:, a]
            for label in ("smooth", "band", "cubic", "nn", "physics_nn"):
                if label in B:
                    est = obs @ B[label]
                else:
                    k = label == "physics_nn"
                    base, X = inputs(obs, geo, B, k)
                    est = base + infer(X, nets[k])
                p = y.copy()
                p[:, q] = est
                total[label] = total.get(label, 0) + int(passed(errors(y, p)).sum())
    return {k: 100 * v / (2 * valid(x).sum()) for k, v in total.items()}
