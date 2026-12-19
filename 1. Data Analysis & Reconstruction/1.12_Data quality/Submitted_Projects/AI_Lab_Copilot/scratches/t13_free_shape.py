"""Track T, t13: train a network that outputs a FREE tip shape (height map) so that lopsided worn tips come out lopsided.

    conda run -n microhack --no-capture-output python scratches/t13_free_shape.py smoke
    conda run -n microhack --no-capture-output python scratches/t13_free_shape.py run --until 2026-12-17T06:30 [--plain] [--workers 4] [--out F:/track_t13]
    ... run --until 2026-12-17T06:30 --resume       # after a restart: from the last saved weights (every 5,000 steps) and the JSON
    conda run -n microhack --no-capture-output python scratches/t13_free_shape.py eval <checkpoint>      # final table once more
Day runs (2026-12-17), from the night's weights, a new learning-rate cycle at a third of the peak, the error head weighted 4x:
    ... run --tag t13b --start copilot/learned/models/t13_free_shape.pt --lr 0.33 --err 0.2 --mix day --until 2026-12-17T15:00   # PC Nick
    ... run --tag t13c --start copilot/learned/models/t13_free_shape.pt --lr 0.33 --err 0.2 --mix night --until 2026-12-17T15:00 # PC 3
    ... heldout <checkpoint>     # the held-out test set (new streams 201-207, demo seeds 800-859): ONLY for the final weights of the day runs

Network: `copilot/learned/free_shape.py` (`--plain`: without the crop branch), transformer part from `t3_doubletip.pt`.
Data: `t13_sim.windows`, made by low-priority workers during the whole run; POOL windows in RAM, the oldest replaced first.
Loss: t10's (|drawn - true| uncut where the true map is above -reach, below that only overshoot), after the best sideways shift of the
drawn map (up to 8 nm, 0.03 nm cost per nm): an image cannot tell where the apex sits sideways, and without this freedom doubt about
the position blurs the map towards round. Reach = height range of the surface under the lines of the newest tip, at most 30 nm.
From step 5,000 on half of the weight is the same error WITHOUT the shift (highest point on highest point), plus the error of the top 2 nm
and the depth of the drawn map where the true highest point is: with the free shift alone the body came out right but its highest point
too close to the middle, so the lopsidedness was drawn too small (side right 79 %, at least half the size 24 %, 240 windows).
Augmentation: mirrored columns, with trace and retrace exchanged and the target mirrored.
Evaluation (own random streams, tips and surfaces never trained): map error after the best shift, both maps cut at the reach, for the network, "tip unchanged"
(delivered tip), the BEST round tip (cap radius, cone angle, plateau fitted to the truth: no round answer can do better) and t3 (the
round-ish network of the demo). Lopsidedness: right minus left and back minus front half-width 5 nm below the apex, drawn against true.
Demo scene: track B's tips and seeds and new ones, all held out, with blind reconstruction (settings of `copilot/mcp/live_tip.py`) on
the lines since an alarm 4 lines after the change. The reconstruction's settings were chosen on tips and seeds like track B's.
"""
import json
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t13_sim as sim                                                # noqa: E402
from copilot import contracts as c                                   # noqa: E402
from copilot.learned.data import CONTEXT, prepare                    # noqa: E402

if __name__ == "__main__":                                           # the workers import this file too and need no torch
    import torch
    import torch.nn.functional as F
    from copilot.learned import free_shape as fs
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    no_grad = torch.no_grad()
else:
    no_grad = lambda f: f                                            # noqa: E731

HY, HX = sim.HY, sim.HX
ROOT = Path(__file__).resolve().parents[1]
POOL, PER_JOB, BATCH = 16000, 16, 28                                # 28: about 8.5 of 10 GB, GPU fully busy
DEPTH = 5.0                                                          # nm below the apex where the half-widths are read
CLEAR = 5.0                                                          # nm: a difference of half-widths that counts as clearly lopsided
CHANGE, ALARM = 200, 204
LINES = (251, 331, 511)                                              # 48, 128 and 308 lines after the alarm

B_TIPS = {"a_tilt_x": (4.0, (8, 0, 0.6, 30, 14)), "b_tilt_diag": (4.0, (8, 5, 0.6, 35, 12, 32)), "c_big": (4.0, (12, 0, 1.0, 45, 18)),
          "d_y": (4.0, (0, 9, 0.6, 14, 30)), "e_ridge": (4.0, (10, 0, 0.3, 60, 8)), "video": (5.0, (9, 3, 0.6, 24, 12, 18))}
B_SEEDS = (0, 1, 2, 3, 6)


def low_priority():
    os.environ["NUMBA_NUM_THREADS"] = "1"
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)          # below normal


# ---------------------------------------------------------------- demo scene
def demo_job(job):
    """One demo scan: (set, seed, tip name) -> windows at LINES, true map, blind reconstruction on the same lines."""
    group, seed, name = job
    import numba
    numba.set_num_threads(1)
    from scipy import ndimage
    from copilot.mcp.real import _SCENE, spike_surface
    from copilot.sim.afm_sim import LoopParams, scan_image
    from copilot.tip.villarrubia import estimate_tip
    if name in B_TIPS:
        r, lobe = B_TIPS[name]
        tip = sim.from_params(c.TipParams(r, lobes=(c.Lobe(*lobe),)), 1.0)
    else:
        rng = np.random.default_rng([1313, 777, seed])
        while True:
            tip = sim.free_tip(rng, 1.0)
            w = sim.half_widths(tip, 1.0, DEPTH)
            if np.nanmax(np.abs([w[1] - w[0], w[3] - w[2]])) >= CLEAR and np.isfinite(w).all() and w.max() < 35:
                break
    z = spike_surface((512, 512), 1.0, seed, _SCENE)
    pad = np.pad(z, ((HY, HY), (HX, HX)), constant_values=-1e9)
    ideal = np.concatenate([sim.contact(pad, sim.from_params(c.NOMINAL_TIP, 1.0), (0, CHANGE)), sim.contact(pad, tip, (CHANGE, 512))])
    fast = "fast" in group                                            # as the agent set the loop in the recorded lopsided scan
    s = scan_image(ideal, pixel_size_nm=1.0, line_rate_hz=11.0 if fast else 3.0, loop=LoopParams(Ki=10000.0, Kp=0.05) if fast else None, scan_seed=seed)
    t, r = s["height_trace"], s["height_retrace"]
    mean = 0.5 * (t + r)
    mean = mean - np.median(mean, axis=1, keepdims=True)
    rows = []
    for L in LINES:
        k, _ = estimate_tip(mean[ALARM:L + 1], 89, 0.8, height_step=0.01)          # as LiveShape._reconstruct
        edge = max(k[0].max(), k[-1].max(), k[:, 0].max(), k[:, -1].max())
        depth = min(-float(edge), 10.0)
        if edge <= -6.0:
            parts, _ = ndimage.label(k >= -depth)
            k = np.where((parts == parts[44, 44]) | (k < -depth), np.minimum(k, 0.0), -20.0)
        full = np.full((2 * HY + 1, 2 * HX + 1), -200.0, np.float32)
        full[:, HX - 44:HX + 45] = np.minimum(k, 0)[4:-4]
        rows.append(dict(x=prepare(t, r, L, 0), line=L, map=tip, blind=full, closed=bool(edge <= -6.0), relief=float(np.ptp(z)), group=group, name=name))
    return rows


def demo_set(workers, small, heldout=False):
    a = 800 if heldout else 700
    jobs = [("track B's tips", s, n) for s in B_SEEDS for n in B_TIPS] + [("new tips", s, "new") for s in range(a, a + 30)] + [("new tips, fast scan", s, "new") for s in range(a + 30, a + 60)]
    if small:
        jobs = jobs[:2] + jobs[30:32] + jobs[-2:]
    with ProcessPoolExecutor(workers, initializer=low_priority) as ex:
        rows = [r for rs in ex.map(demo_job, jobs) for r in rs]
    return rows


# ---------------------------------------------------------------- pool
class Pool:
    """Windows in RAM; a thread collects finished jobs and writes them over the oldest ones."""

    def __init__(self, size, workers, first=0, options=None):
        self.size, self.n, self.made, self.error, self.first, self.options = size, 0, 0, None, first, options or {}
        self.x = np.zeros((size, 2, CONTEXT, 512), np.float16)
        self.map = np.zeros((size, 2 * HY + 1, 2 * HX + 1), np.float16)
        self.relief, self.px = np.zeros(size, np.float32), np.zeros(size, np.float32)
        self.ex, self.stop, self.workers = ProcessPoolExecutor(workers, initializer=low_priority), False, workers
        self.thread = threading.Thread(target=self._fill, daemon=True)
        self.thread.start()

    def _fill(self):
        number, todo = self.first, set()
        try:
            while not self.stop:
                while len(todo) < 2 * self.workers:
                    todo.add(self.ex.submit(sim.windows, (1, number, PER_JOB, None, None, self.options)))
                    number += 1
                done, todo = wait(todo, timeout=5, return_when=FIRST_COMPLETED)
                for f in done:
                    d = f.result()
                    for j in range(len(d["x"])):
                        i = self.made % self.size
                        self.x[i], self.map[i], self.relief[i], self.px[i] = d["x"][j], d["map"][j], d["relief"][j], d["px"][j]
                        self.made += 1
                        self.n = min(self.made, self.size)
        except Exception as e:                                       # seen by the training loop, which stops
            self.error = e
        for f in todo:
            f.cancel()

    def batch(self, rng, n):
        if self.error:
            raise self.error
        i = rng.integers(0, self.n, n)
        return [torch.from_numpy(a[i]) for a in (self.x, self.map, self.relief, self.px)]

    def close(self):
        self.stop = True
        self.thread.join(20)
        self.ex.shutdown(cancel_futures=True)


# ---------------------------------------------------------------- loss
def plain_error(pred, true, relief, bounded=False):
    """t10's map_loss: per sample, nm. bounded (evaluation): both maps cut at -reach, so a too sharp map costs at most the reach."""
    floor = -relief.view(-1, 1, 1)
    if bounded:
        pred = torch.maximum(pred, floor)
        true = torch.maximum(true, floor)
    up = true > floor
    err = torch.where(up, (pred - true).abs(), F.relu(pred - floor))
    return err.flatten(1).sum(1) / (up | (pred > floor)).flatten(1).sum(1).clamp(min=1)


def shifts(px):
    """(81, 2) shifts in px per sample: up to 8 nm at 1 nm/px, up to 2 px at 5 nm/px."""
    one = torch.arange(-8, 9, 2)
    five = torch.tensor([-2, -2, -1, -1, 0, 1, 1, 2, 2])
    g = [torch.cartesian_prod(a, a) for a in (one, five)]
    return torch.stack([g[1] if p > 2 else g[0] for p in px.tolist()]).to(px.device)


def shifted(pred, s):
    """pred moved by s (B, 2) px (rows, columns); what comes in from outside repeats the edge."""
    B, H, W = pred.shape
    r = (torch.arange(H, device=pred.device)[None] - s[:, :1]).clamp(0, H - 1)
    q = (torch.arange(W, device=pred.device)[None] - s[:, 1:]).clamp(0, W - 1)
    return pred[torch.arange(B, device=pred.device)[:, None, None], r[:, :, None], q[:, None, :]]


def aligned_error(pred, true, relief, px, cost=0.03, bounded=False):
    """`plain_error` after the best sideways shift; gradient through the chosen shift only."""
    S = shifts(px)
    with torch.no_grad():
        e = torch.stack([plain_error(shifted(pred, S[:, k]), true, relief, bounded) + cost * S[:, k].float().norm(dim=1) * px for k in range(S.shape[1])], 1)
        best = S[torch.arange(len(S), device=S.device), e.argmin(1)]
    return plain_error(shifted(pred, best), true, relief, bounded)


def apex_error(pred, true, relief):
    """No shift: whole map, the top 2 nm, and how far the drawn map is below its own top at the true highest point (the centre)."""
    top = (true > -2).float()
    near = ((pred - true).abs() * top).flatten(1).sum(1) / top.flatten(1).sum(1)
    return 0.5 * plain_error(pred, true, relief) + near - 0.5 * pred[:, HY, HX]


# ---------------------------------------------------------------- evaluation
def best_round(true, relief, px):
    """Lowest aligned error any round tip can reach, per sample: cap radius x cone angle x plateau on a grid."""
    grid = [(r, a, p) for r in (2, 3, 5, 7, 10, 14, 19, 25, 33, 45, 60, 85) for a in (12, 15, 20, 28, 40) for p in (0, 3, 7, 13, 22)]
    table = {p: torch.from_numpy(np.stack([sim.from_params(c.TipParams(*g), p) for g in grid])).to(DEV) for p in set(px.tolist())}
    err = []
    for t, r, p in zip(true, relief, px):
        K = table[float(p)]
        e = plain_error(K, t[None], r.expand(len(K)), True)
        near = e.argsort()[:12]
        e = aligned_error(K[near], t.expand(len(near), -1, -1), r.expand(len(near)), p.expand(len(near)), 0.0, True)
        err.append(e.min())
    return torch.stack(err)


@no_grad
def maps_of(net, x, px, mirror=True):
    out = np.empty((len(x), 2 * HY + 1, 2 * HX + 1), np.float32)
    for p in np.unique(px):
        i = np.flatnonzero(px == p)
        for a in range(0, len(i), 16):
            out[i[a:a + 16]] = fs.draw(net, x[i[a:a + 16]], p, mirror)[0]
    return out


@no_grad
def errors(K, d):
    """Aligned error of maps against the truth of set d, per sample."""
    return np.concatenate([aligned_error(torch.from_numpy(K[a:a + 64]).to(DEV).float(), d["T"][a:a + 64], d["R"][a:a + 64], d["P"][a:a + 64], 0.0, True).cpu().numpy()
                           for a in range(0, len(K), 64)])


def lopsided(K, true, px, relief):
    """Right minus left and back minus front half-width at DEPTH, drawn against true, where the surface reaches deep enough."""
    a, b = [], []
    for k, t, p, r in zip(K, true, px, relief):
        if r < DEPTH + 1:
            continue
        w, v = sim.half_widths(t.astype(np.float32), p, DEPTH), sim.half_widths(fs.recentred(k), p, DEPTH)
        for i in (0, 2):
            if np.isfinite(w[i:i + 2]).all():
                a.append(w[i + 1] - w[i])
                b.append(v[i + 1] - v[i] if np.isfinite(v[i:i + 2]).all() else 0.0)        # open: no answer, counts as "round"
    a, b = np.array(a), np.array(b)
    clear = np.abs(a) >= CLEAR
    return {"n": len(a), "n_clear": int(clear.sum()), "correlation": float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None,
            "mean_error_nm": float(np.abs(a - b).mean()) if len(a) else None, "mean_true_size_nm": float(np.abs(a).mean()) if len(a) else None,
            "side_right": float((np.sign(b[clear]) == np.sign(a[clear])).mean()) if clear.any() else None,
            "side_right_and_half_the_size": float(((b * np.sign(a) >= 0.5 * np.abs(a)) & clear).sum() / clear.sum()) if clear.any() else None}


def make_eval(workers, small, heldout=False):
    k, o = (1 if small else 20), (100 if heldout else 0)
    sets = {"lopsided tips, spikes and pillars": (101, k, "free", "spikes"), "lopsided tips, organisers' surfaces": (102, k, "free", "organisers"),
            "lopsided tips, sparse surfaces": (103, k // 2 or 1, "free", "sparse"), "pyramid tips (kind never trained), spikes and pillars": (104, k, "pyramid", "spikes"),
            "round tips, spikes and pillars": (105, k // 2 or 1, "round", "spikes"), "tip unchanged, spikes and pillars": (106, k // 2 or 1, "nominal", "spikes"),
            "organisers' damaged tips, their surfaces": (107, k // 2 or 1, "organisers", "organisers")}
    out = {}
    with ProcessPoolExecutor(workers, initializer=low_priority) as ex:
        for name, (stream, n, fam, sc) in sets.items():
            ds = list(ex.map(sim.windows, [(stream + o, i, 12, fam, sc) for i in range(n)]))
            out[name] = {q: np.concatenate([d[q] for d in ds if len(d["x"])]) for q in ds[0]}
    rows = demo_set(workers, small, heldout)
    for L in LINES:
        for g in ("track B's tips", "new tips", "new tips, fast scan"):
            rs = [r for r in rows if r["line"] == L and r["group"] == g]
            out[f"demo scene, {g}, {L - ALARM + 1} lines after the alarm"] = dict(
                x=np.stack([r["x"] for r in rs]), map=np.stack([r["map"] for r in rs]).astype(np.float16), relief=np.array([min(r["relief"], 14.0) for r in rs]),
                px=np.ones(len(rs)), blind=np.stack([r["blind"] for r in rs]), closed=np.array([r["closed"] for r in rs]))
    t3 = t3_net()
    for name, d in out.items():
        d["T"], d["R"], d["P"] = (torch.from_numpy(np.asarray(d[q], np.float32)).to(DEV) for q in ("map", "relief", "px"))
        unchanged = np.stack([sim.from_params(c.NOMINAL_TIP, p) for p in d["px"]])
        old = t3(d["x"], d["px"])
        d["fixed"] = {"unchanged": float(errors(unchanged, d).mean()), "best_round": float(best_round(d["T"], d["R"], d["P"]).mean()),
                      "t3": float(errors(old, d).mean()), "t3_lopsided": lopsided(old, d["map"], d["px"], d["relief"])}
        if "blind" in d:
            d["fixed"] |= {"blind": float(errors(d["blind"], d).mean()), "blind_closed": float(d["closed"].mean()),
                           "blind_lopsided": lopsided(d["blind"], d["map"], d["px"], d["relief"]),
                           "blind_rms8": rms8(d["blind"], d["map"]), "t3_rms8": rms8(old, d["map"]), "unchanged_rms8": rms8(unchanged, d["map"])}
    return out


def rms8(K, true):
    """Track B's tip error (copilot.viewer.tip_compare): rms height difference down to 8 nm, apex on apex, no shift. Mean over the scans."""
    e = []
    for k, t in zip(K, true):
        a, b = np.maximum(fs.recentred(k), -8), np.maximum(t.astype(np.float32), -8)
        e.append(np.sqrt(np.mean((a - b)[(a > -8) | (b > -8)] ** 2)))
    return float(np.mean(e))


def t3_net():
    from copilot.learned.tipnet import TipNetDense
    torch.backends.mha.set_fastpath_enabled(False)
    net = TipNetDense()
    sd = torch.load(ROOT / "copilot/learned/models/t3_doubletip.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(sd.get("model", sd))
    net = net.to(DEV).eval()

    @no_grad
    def run(x, px):
        return np.concatenate([net(torch.from_numpy(x[a:a + 16].astype(np.float32)).to(DEV), torch.from_numpy(np.asarray(px[a:a + 16], np.float32)).to(DEV))["kernel"]
                               .float().cpu().numpy() for a in range(0, len(x), 16)])
    return run


def evaluate(net, ev):
    net.eval()
    res = {}
    for name, d in ev.items():
        K = maps_of(net, d["x"], d["px"])
        e = errors(K, d)
        res[name] = {"n": len(e), "error_nm": {"network": float(e.mean()), **{k: v for k, v in d["fixed"].items() if k in ("unchanged", "best_round", "t3", "blind")}},
                     "lopsided": {"network": lopsided(K, d["map"], d["px"], d["relief"]), "t3": d["fixed"]["t3_lopsided"]}}
        if "after" in d:
            res[name]["network_error_by_lines_since_change"] = {f"{a}-{b}": float(e[(d["after"] >= a) & (d["after"] <= b)].mean())
                                                                for a, b in ((16, 47), (48, 127), (128, 128)) if ((d["after"] >= a) & (d["after"] <= b)).any()}
        if "blind" in d:
            res[name]["lopsided"]["blind"] = d["fixed"]["blind_lopsided"]
            res[name]["blind_closed_share"] = d["fixed"]["blind_closed"]
            res[name]["rms_error_to_8nm"] = {"network": rms8(K, d["map"]), **{k[:-5]: d["fixed"][k] for k in ("blind_rms8", "t3_rms8", "unchanged_rms8")}}
    net.train()
    if DEV == "cuda":
        torch.cuda.empty_cache()
    return res


def fmt(res):
    def f(v, s="{:.2f}"):
        return "-" if v is None else s.format(v)
    out = []
    for name, r in res.items():
        e, l = r["error_nm"], r["lopsided"]
        out.append(f"    {name} (n {r['n']}): error " + ", ".join(f"{k} {v:.2f}" for k, v in e.items()) + " nm; "
                   + "; ".join(f"{k}: corr {f(v['correlation'])}, mean error {f(v['mean_error_nm'], '{:.1f}')}, side {f(v['side_right'], '{:.0%}')}, "
                               f"side+size {f(v['side_right_and_half_the_size'], '{:.0%}')}" for k, v in l.items())
                   + (f"; rms8 {({k: round(v, 2) for k, v in r['rms_error_to_8nm'].items()})}, blind closed {r['blind_closed_share']:.0%}" if "rms_error_to_8nm" in r else ""))
    return "\n".join(out)


# ---------------------------------------------------------------- checks and training
def self_check():
    rng = np.random.default_rng(5)
    t = np.stack([sim.free_tip(rng, 1.0) for _ in range(6)])
    T, R, P = torch.from_numpy(t).to(DEV), torch.full((6,), 15.0, device=DEV), torch.ones(6, device=DEV)
    s = torch.tensor([[0, 4]] * 6, device=DEV)
    assert aligned_error(T, T, R, P).max() == 0
    assert (aligned_error(shifted(T, s), T, R, P, 0.0) < 0.35 * plain_error(shifted(T, s), T, R)).all()        # a pure shift is (nearly) free
    mirrored = T.flip(2)
    assert aligned_error(mirrored, T, R, P, 0.0).mean() > 0.3                                                  # a mirrored tip is not
    # no round prior: the best round tip is clearly worse than the true lopsided one, and the loss sees it
    assert best_round(T, R, P).mean() > 0.3
    # the mirror augmentation is right: the image of the mirrored surface with the mirrored tip is the mirrored image
    z = sim.spike_scene(np.random.default_rng(1), 560, 1.0)[:CONTEXT, :512]
    pad = lambda a: np.pad(a, ((HY, HY), (HX, HX)), constant_values=-1e9)                                      # noqa: E731
    assert np.array_equal(sim.contact(pad(z[:, ::-1]), t[0][:, ::-1]), sim.contact(pad(z), t[0])[:, ::-1])
    # the demo scan made here is track B's scan
    from copilot.mcp.real import real_scene
    tip = c.TipParams(4.0, lobes=(c.Lobe(8, 5, 0.6, 35, 12, 32),))
    w = real_scene(seed=6, tip_after=tip)(0)
    recs = [w.step() for _ in range(332)]
    mine = [r for r in demo_job(("track B's tips", 6, "b_tilt_diag")) if r["line"] == 331][0]["x"]
    theirs = prepare(np.stack([r.height_trace for r in recs]), np.stack([r.height_retrace for r in recs]), 331, 0)
    print(f"loss, mirror and alignment: ok; demo scan against real_scene: largest difference {np.abs(mine.astype(np.float32) - theirs).max():.3f} nm", flush=True)
    assert np.abs(mine.astype(np.float32) - theirs).max() < 0.1


def save(path, net, step):
    torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, "with_crops": net.with_crops, "step": step},
               path.with_suffix(".part"))
    os.replace(path.with_suffix(".part"), path)                      # a restart while writing leaves the older file whole


def start_net(plain):
    net = fs.FreeShapeNet(with_crops=not plain)
    sd = torch.load(ROOT / "copilot/learned/models/t3_doubletip.pt", map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    missing, extra = net.base.load_state_dict(sd, strict=False)
    assert not missing and all(k.startswith("dense.") for k in extra), (missing, extra)
    return net.to(DEV)


def train(until, smoke, plain, workers, folder, resume=False, name="t13", start=None, lr=1.0, err_w=0.05, options=None):
    torch.manual_seed(0)
    t0 = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    tag = ("_plain" if plain else "") + ("_smoke" if smoke else "")
    out = ROOT / "results/track_t" / f"{name}_free_shape{tag}.json"
    tag = name + tag                                                 # weight files: <name>[_plain][_smoke]_<step>.pt
    ev = make_eval(workers, smoke)
    print(f"test sets: { {k: len(d['x']) for k, d in ev.items()} }; {time.time() - t0:.0f} s", flush=True)
    hist, s0, begin = [], 0, None
    if resume:                                                       # the mean weights; the optimiser starts anew with a short warm-up
        saved = torch.load(folder / f"{tag}_last.pt", map_location="cpu", weights_only=True)
        s0 = saved["step"]
        hist = [h for h in json.loads(out.read_text())["history"] if h["step"] <= s0] if out.is_file() else []
        begin = datetime.fromisoformat(hist[0]["time"]).timestamp() if hist else None
        print(f"resumed at step {s0}, {len(hist)} earlier evaluations", flush=True)
    made0 = hist[-1]["windows_made"] if hist else 0
    pool = Pool(256 if smoke else POOL, workers, (made0 // PER_JOB + 1000 if resume else 0) + (10 ** 7 if start else 0), options)
    while pool.n < (128 if smoke else 4000) and not pool.error:
        time.sleep(1)
    print(f"{pool.n} training windows after {time.time() - t0:.0f} s", flush=True)
    net = start_net(plain)
    ema = start_net(plain).requires_grad_(False)
    if start and not resume:                                          # a day run: the night's weights, never overwritten (new file names)
        saved = torch.load(start, map_location="cpu", weights_only=True)
    if resume or start:
        for m in (net, ema):
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["model"].items()})
    new = [p for n, p in net.named_parameters() if not n.startswith("base.")]
    old = [p for n, p in net.named_parameters() if n.startswith("base.")]
    peak = [2e-4 * lr] + ([6e-4 * lr] if new else [])
    opt = torch.optim.AdamW([{"params": old}] + ([{"params": new}] if new else []), 2e-4, weight_decay=.02)
    rng, flip = np.random.default_rng(3), np.random.default_rng(4)
    s, run, every, acc = s0, [], (30 if smoke else 5000), 0
    begin = begin or time.time()                                     # a resumed run keeps the old timetable of the learning rate
    started = time.time()
    reader, ahead = ThreadPoolExecutor(1), deque()
    end = time.time() + 60 if smoke else until.timestamp()
    while True:
        now = time.time()
        last = s >= s0 + (5 if resume else 60) if smoke else now >= end
        if (s % every == 0 and (s > s0 or not resume)) or last:
            r = evaluate(ema, ev)
            hist.append({"step": s, "time": datetime.now().isoformat(timespec="seconds"), "windows_made": made0 + pool.made, **r})
            out.write_text(json.dumps({"about": __doc__.split("\n")[0], "with_crops": not plain, "start": str(start), "lr": lr, "err_weight": err_w,
                                       "options": {k: list(v) if isinstance(v, tuple) else v for k, v in (options or {}).items()}, "history": hist}, indent=1))
            print(f"step {s} {datetime.now():%H:%M:%S} windows made {pool.made}, train loss {np.mean(run) if run else float('nan'):.2f} nm, GPU "
                  f"{torch.cuda.max_memory_reserved() / 1e9 if DEV == 'cuda' else 0:.1f} GB\n{fmt(r)}", flush=True)
            run = []
            save(folder / f"{tag}_last.pt", ema, s)
            if s % 20000 == 0 or last:
                save(folder / f"{tag}_{s}.pt", ema, s)
        if last:
            break
        part = min((now - begin) / max(end - begin, 1), 1.0)         # cosine over the time that is left, short warm-up
        for g, lr in zip(opt.param_groups, peak):
            g["lr"] = lr * min(1, (s - s0 + 1) / 1000) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * part)))
        x, true, relief, px = (a.to(DEV).float() for a in (ahead.popleft().result() if ahead else pool.batch(rng, BATCH)))
        while len(ahead) < 3:                                        # the next batches are read while the GPU works
            ahead.append(reader.submit(pool.batch, rng, BATCH))
        if flip.random() < 0.5:
            x, true = x.flip(3).flip(1), true.flip(2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            o = net(x, px)
        e = aligned_error(o["kernel"].float(), true, relief, px)
        loss = (0.5 * e + apex_error(o["kernel"].float(), true, relief) + err_w * (o["log_err"].float() - torch.log(e.detach() + 0.05)).abs()).mean()
        opt.zero_grad(); loss.backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if torch.isfinite(g):
            opt.step()
        s += 1
        with torch.no_grad():
            m = min(0.999, (s + 1) / (s + 20))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - m)
        acc = e.detach().mean() + (acc if s % 200 != 1 else 0)
        if s % 200 == 0:                                             # mean of every step of the last 200, for the status page (t13_status.py)
            run.append(acc.item() / 200)
            if not smoke:
                with open(folder / ("loss.csv" if name == "t13" else f"{name}_loss.csv"), "a") as f:
                    f.write(f"{s},{run[-1]:.4f},{datetime.now().isoformat(timespec='seconds')}\n")
        if s - s0 in (20, 200, 1000):
            print(f"  step {s}: {(time.time() - started) / (s - s0) * 1000:.0f} ms per step, loss {e.mean().item():.2f} nm", flush=True)
    reader.shutdown()
    pool.close()
    print("finished", flush=True)


if __name__ == "__main__":
    arg = lambda name, default: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default            # noqa: E731
    torch.backends.mha.set_fastpath_enabled(False)
    folder, workers = Path(arg("--out", "F:/track_t13")), int(arg("--workers", 4))
    BATCH = int(arg("--batch", BATCH))
    day = dict(name=arg("--tag", "t13"), start=arg("--start", None), lr=float(arg("--lr", 1.0)), err_w=float(arg("--err", 0.05)),
               options=sim.DAY_MIX if arg("--mix", "night") == "day" else None)
    if "smoke" in sys.argv:
        if "--resume" not in sys.argv and "--start" not in sys.argv:
            self_check()
        train(None, True, "--plain" in sys.argv, workers, folder, "--resume" in sys.argv, **day)
        print("all checks passed")
    elif "run" in sys.argv:
        train(datetime.fromisoformat(arg("--until", "2026-12-17T06:30")), False, "--plain" in sys.argv, workers, folder, "--resume" in sys.argv, **day)
    elif "heldout" in sys.argv:                                      # final weights only; the same windows on every PC (printed digest)
        ckpt = Path(arg("heldout", None))
        ev = make_eval(workers, "--small" in sys.argv, heldout=True)              # --small: only to test this path, with smoke weights
        import hashlib
        digest = hashlib.sha256(b"".join(np.ascontiguousarray(d["x"]).tobytes() for d in ev.values())).hexdigest()[:16]
        r = evaluate(fs.load(ckpt, DEV), ev)
        print(f"held-out set digest {digest}\n{fmt(r)}")
        (ROOT / "results/track_t" / f"{ckpt.stem}_heldout.json").write_text(json.dumps({"checkpoint": str(ckpt), "digest": digest, **r}, indent=1))
    elif "eval" in sys.argv:
        print(fmt(evaluate(fs.load(arg("eval", None), DEV), make_eval(workers, False))))
