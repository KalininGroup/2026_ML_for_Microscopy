"""Track T, t11: a view built for 1 nm pixels (users' H1, supervisor 2026-12-16 18:00): the scan is averaged over f x f pixel blocks
INSIDE the view, so that 5 to 40 nm shifts become short in pixels again (t7 places ~80 % below about 8 px, ~10 % above).

    conda run -n microhack --no-capture-output python scratches/t11_view1nm.py smoke
    conda run -n microhack --no-capture-output python scratches/t11_view1nm.py run --until 2026-12-17T06:30

View (f = 2 or 4): the last 128 f lines over the full scan width at 1 nm, averaged over f x f blocks -> 128 rows x (width / f) columns,
each row minus its median, repeated periodically to 512 columns (keeps the copy's direction); missing lines at the top (early in a
scan) are zeros. Network pixel-size input = f. Demo scene (512 px wide): f = 2 -> 256 columns, tiled twice; the first answers
16 to 64 lines after an alarm at line 200 hold 216 to 264 lines, i.e. 108 to 132 rows of the 2x view (top padded where fewer).
Training (simulated here, no data copy): clean 1 nm scans of thin scenes (fibres, rings, sparse kinds) from train, train_sparse,
clean_calib, clean_sparse; a second apex from the organisers' range is synthesised at native 1 nm in the region before averaging
(maximum rule, onset row with >= |dv| + 8 f lines after it), kept only if separable (t7's rule on the region, >= 50 f copy pixels);
separable views (about 2 % of candidates) go to a replay buffer: 2,000 before the first step, 64 candidates per step
after it (about 1.3 new views per step), at most 16,000 kept. "No second apex" (class from t9): clean views and blunted / fractured / debris views after the
onset (train lists, 1 nm, thin scenes). Batch 32: 16 from the buffer (shift label), 8 clean, 8 damaged (NONE). Model: t9's head
(shift bins + NONE) on the t7 backbone (t7_separable.pt), lr 1e-4, up to 60,000 steps or --until.
Tests: t7's own real separable 1 nm windows (559 from 172 double-tip scans, none used here), as views ending at the same scan line
(f = 2 and f = 4); 1 nm tune views of thin scenes without a second apex (unchanged / blunted / fractured / debris) for false finds;
track B's demo test (`real_scene` seeds 500-547 double / blunt / fresh, alarm at line 200, the first four answers, f = 2).
Marks (as t9, 1 nm): >= 40 % found and placed within 5 nm, mirrored <= 5 %; false finds <= 5 % unchanged, <= 10 % per damage kind;
demo: track B's gate (blunt and fresh wrongly present in at most 1 of 48 each).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
import t7_separable as t7                                            # noqa: E402
import t9_overnight as t9                                            # noqa: E402
from copilot.official import datasets                                # noqa: E402

DEV = t5.DEV
FACTORS = (2, 4)


def view(trace, retrace, line, f):
    """(2, 128, 512) float32 view of lines line-128f+1 .. line, full width, f x f block means, rows median-free, tiled."""
    n = trace.shape[1] // f * f
    lo = line - 128 * f + 1
    rows = []
    for img in (trace, retrace):
        part = np.asarray(img[max(lo, 0):line + 1, :n], np.float64)
        part = part[(part.shape[0] % f):]                               # whole blocks only (drops the oldest lines)
        b = part.reshape(part.shape[0] // f, f, n // f, f).mean((1, 3))
        b = b - np.median(b, axis=1, keepdims=True)
        b = np.tile(b, (1, -(-512 // b.shape[1])))[:, :512]
        x = np.zeros((128, 512), np.float32)
        x[128 - len(b):] = b[-128:]
        rows.append(x)
    return np.stack(rows)


def view_t(region, f):
    """Torch version for synthesised regions: region (2, 128 f, W) at 1 nm -> (2, 128, 512)."""
    W = region.shape[2] // f * f
    b = region[:, :, :W].reshape(2, 128, f, W // f, f).mean((2, 4))
    b = b - torch.quantile(b, 0.5, dim=2, keepdim=True)        # = numpy median (mean of the two middle values)
    reps = -(-512 // b.shape[2])
    return b.repeat(1, 1, reps)[:, :, :512]


def scan_job(job):
    """Full 1 nm scan (float16 trace, retrace) and its onset; for damaged scans only lines from onset + 32 on are used."""
    name, i = job
    lab = datasets.label(name, i)
    s = datasets.generate(lab)
    return s["height_trace"].astype(np.float16), s["height_retrace"].astype(np.float16), lab["onset_line"], lab["degradation_class"]


def entries(names, classes, most, seed, which="train"):
    js = [(n, i) for n in names for i in range(datasets.LISTS[n]["n"])
          if (l := datasets.label(n, i))["pixel_size_nm"] == 1.0 and l["sample_category"] in t7.THIN and l["degradation_class"] in classes
          and (which == "any" or t9.part(n, i, which) or n.startswith("clean"))]
    rng = np.random.default_rng(seed)
    return [js[k] for k in np.sort(rng.choice(len(js), min(most, len(js)), replace=False))]


def load_scans(jobs, workers=6):
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(scan_job, jobs))


def synth_region(scans, f, g):
    """One candidate: region at 1 nm with a synthetic second apex. Returns (view (2,128,512), du, dv, dz, separable)."""
    k = int(torch.randint(len(scans), (1,), generator=g))
    tr, rt, _, _ = scans[k]
    H = tr.shape[0]
    L = int(torch.randint(128 * f - 1, H, (1,), generator=g))
    reg = torch.from_numpy(np.stack([tr[L - 128 * f + 1:L + 1], rt[L - 128 * f + 1:L + 1]]).astype(np.float32)).to(DEV)
    u = lambda: float(torch.rand(1, generator=g))
    dist, ang, dz = 5 + 35 * u(), 2 * np.pi * u(), 3 * u()
    du, dv = int(round(dist * np.cos(ang))), int(round(dist * np.sin(ang)))
    R = 128 * f
    r0 = int(u() * (R - abs(dv) - 8 * f + 1))
    sh = torch.full_like(reg, -1e4)
    rs, re = max(r0, dv), min(R, R + dv)
    cs, ce = max(0, du), min(reg.shape[2], reg.shape[2] + du)
    if rs < re and cs < ce:
        sh[:, rs:re, cs:ce] = reg[:, rs - dv:re - dv, cs - du:ce - du]
    out = reg.clone()
    out[:, r0:] = torch.maximum(reg[:, r0:], sh[:, r0:] - dz)
    nc, nu = t7.copy_stats(reg[0][None], out[0][None], [du], [dv])
    ok = bool((nc[0] >= t7.MIN_COPY * f) & (4 * nc[0] >= 3 * nu[0]))
    x = view_t(out, f)
    dun = float(du)
    if u() < 0.5:
        x = x.flip(-1)[[1, 0]]
        dun = -dun
    return x, dun, float(dv), dz, ok


def none_view(scans, f, g, damaged):
    k = int(torch.randint(len(scans), (1,), generator=g))
    tr, rt, on, _ = scans[k]
    lo = max(128 * f - 1, on + 32 if damaged else 0)
    L = int(torch.randint(lo, tr.shape[0], (1,), generator=g)) if lo < tr.shape[0] else tr.shape[0] - 1
    x = torch.from_numpy(view(tr, rt, L, f)).to(DEV)
    return x.flip(-1)[[1, 0]] if float(torch.rand(1, generator=g)) < 0.5 else x


def real_views(workers=6):
    """t7's real separable 1 nm windows as views (f = 2, 4) ending at the same scan line."""
    real, info = t7.real_eval(["tune", "tune_sparse", "train", "train_sparse"], workers)
    one = np.flatnonzero((real["px"] == 1.0).numpy())
    scans = sorted(set(real["scan"][one]))
    gen = {}
    with ProcessPoolExecutor(workers) as pool:
        for s, r in zip(scans, pool.map(scan_job, [(s.rsplit("_", 1)[0], int(s.rsplit("_", 1)[1])) for s in scans])):
            gen[s] = r
    out = {}
    for f in FACTORS:
        x = np.stack([view(gen[real["scan"][k]][0], gen[real["scan"][k]][1], int(real["line"][k]), f) for k in one])
        out[f] = dict(x=torch.from_numpy(x), px=torch.full((len(one),), float(f)), du=real["du"][one], dv=real["dv"][one],
                      scan=real["scan"][one], cat=real["cat"][one])
    return out, len(scans)


def negative_views(per, workers=6):
    out = {}
    for cls, name in ((0, "tip unchanged"), (1, "blunted"), (2, "fractured"), (4, "debris")):
        sc = load_scans(entries(["tune", "tune_sparse"], (cls,), per, 20 + cls, "any"), workers)
        g = torch.Generator().manual_seed(cls)
        for f in FACTORS:
            xs = torch.stack([none_view(sc, f, g, cls > 0).cpu() for _ in range(4 * len(sc))])
            out[(name, f)] = dict(x=xs, px=torch.full((len(xs),), float(f)))
    return out


def demo_runs(seeds):
    """Track B's test: per seed double / blunt / fresh scan, alarm at 200, views (f = 2) at the first four answer lines."""
    from copilot.mcp.real import double_tip, real_scene
    rows = []
    for sd in seeds:
        tip = double_tip(sd)
        for kind, make, i in (("double", real_scene(seed=sd, tip_after=tip), 0), ("blunt", real_scene(seed=sd), 0),
                              ("fresh", real_scene(seed=sd), 1)):
            w = make(i)
            recs = [w.step() for _ in range(265)]
            tr = np.stack([r.height_trace for r in recs]); rt = np.stack([r.height_retrace for r in recs])
            x = np.stack([view(tr, rt, L, 2) for L in (216, 232, 248, 264)])
            lob = tip.lobes[0]
            rows.append((kind, sd, x, lob.du_nm, lob.dv_nm))
    return rows


@torch.no_grad()
def logits_of(net, x, px):
    net.eval()
    out = []
    for i in range(0, len(x), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(x[i:i + 64].to(DEV).float(), px[i:i + 64].to(DEV))[0].float().cpu())
    net.train()
    return torch.cat(out)


def evaluate(net, ev, final=False):
    res = {}
    for f, d in ev["real"].items():
        a = logits_of(net, d["x"], d["px"]).argmax(1)
        fd, h, m = t9.scores(a, d["du"], d["dv"])
        res[f"real 1 nm separable, view {f}x"] = {"n": len(fd), "found": float(fd.mean()), "found_within_5nm": float(h.mean()),
                                                  "mirrored": float(m.mean()),
                                                  "per_scene": {c: float(h[d["cat"] == c].mean()) for c in np.unique(d["cat"])}}
        if final:
            res[f"real 1 nm separable, view {f}x"]["range_95_over_scans"] = t9.boot(h, m, d["scan"], np.ones(len(h), bool))
    for (name, f), d in ev["neg"].items():
        fd = t9.scores(logits_of(net, d["x"], d["px"]).argmax(1))[0]
        res[f"false finds: {name}, view {f}x"] = {"n": len(fd), "found": float(fd.mean())}
    demo = ev["demo_final"] if final else ev["demo"]
    x = torch.from_numpy(np.concatenate([r[2] for r in demo]))
    a = logits_of(net, x, torch.full((len(x),), 2.0)).argmax(1).view(len(demo), 4)
    tab = {}
    for k, (kind, sd, _, du, dv) in enumerate(demo):
        fd, h, _ = t9.scores(a[k], torch.full((4,), du), torch.full((4,), dv))
        t = tab.setdefault(kind, [0, 0, 0])
        t[0] += 1; t[1] += int(fd.any()); t[2] += int(h.any())
    res["demo"] = {k: {"scans": v[0], "present_in_first_4": v[1], "shift_within_5nm_in_first_4": v[2] if k == "double" else None}
                   for k, v in tab.items()}
    return res


def fmt(r):
    s = []
    for k, v in r.items():
        if k.startswith("real"):
            s.append(f"{k}: {v['found_within_5nm']:.0%} (found {v['found']:.0%}, mir {v['mirrored']:.0%}, n {v['n']})")
    s.append("false finds: " + "; ".join(f"{k[13:]} {v['found']:.0%}" for k, v in r.items() if k.startswith("false")))
    d = r["demo"]
    s.append("demo: " + "; ".join(f"{k} present {v['present_in_first_4']}/{v['scans']}" +
                                  (f", shift right {v['shift_within_5nm_in_first_4']}" if k == "double" else "") for k, v in d.items()))
    return "\n    ".join(s)


def self_check():
    # the view of a scan equals the torch view of the same region; a vertical line pair 12 px apart becomes 3 px at f = 4
    rng = np.random.default_rng(0)
    tr = rng.normal(size=(1024, 1024)).astype(np.float32); rt = tr + 0.1
    for f in FACTORS:
        a = view(tr, rt, 1023, f)
        b = view_t(torch.from_numpy(np.stack([tr[1024 - 128 * f:], rt[1024 - 128 * f:]])), f).numpy()
        assert np.allclose(a, b, atol=1e-4), f
    a = view(tr, rt, 300, 4)
    assert np.all(a[:, :128 - 75] == 0) and np.any(a[:, -1] != 0)       # 300 lines -> 75 rows of the 4x view, top zeros
    img = np.zeros((1024, 1024), np.float32); img[:, 400:404] = 3; img[:, 412:416] = 2
    v = view(img, img, 1023, 4)[0, -1]
    peaks = np.flatnonzero(v[:256] > 0.3)
    assert peaks.min() == 100 and peaks.max() == 103, peaks
    print("view: ok (numpy = torch, top padding, 12 px -> 3 px at f = 4)", flush=True)


def main(steps, until, smoke):
    torch.manual_seed(0)
    t0 = time.time()
    k = 0.04 if smoke else 1.0
    clean = load_scans(entries(["train", "train_sparse", "clean_calib", "clean_sparse"], (0,), int(1800 * k), 0))
    damaged = load_scans(entries(["train", "train_sparse"], (1, 2, 4), int(450 * k), 1))
    print(f"train scans (1 nm, thin scenes): clean {len(clean)}, damaged {len(damaged)}; {time.time()-t0:.0f}s", flush=True)
    real, n_scans = real_views()
    if smoke:
        real = {f: {kk: v[:64] for kk, v in d.items()} for f, d in real.items()}
    ev = {"real": real, "neg": negative_views(4 if smoke else 60),
          "demo": demo_runs(range(500, 502) if smoke else range(500, 512))}
    ev["demo_final"] = ev["demo"] if smoke else demo_runs(range(500, 548))
    print(f"test: real separable 1 nm windows {len(real[2]['px'])} from {n_scans} scans; negatives "
          f"{ {k_[0]: len(v['px']) for k_, v in ev['neg'].items() if k_[1] == 2} } per view; demo {len(ev['demo'])} / "
          f"{len(ev['demo_final'])} scans; {time.time()-t0:.0f}s", flush=True)
    net = t9.Net().to(DEV)
    net.load_state_dict(t9.Net.adapt(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    g = torch.Generator().manual_seed(2)
    buf_x, buf_y, buf_f = [], [], []                                   # replay buffer of separable synthetic views
    tried = kept = 0
    hist, every = [], (20 if smoke else 5000)
    tag = "_smoke" if smoke else ""
    out = t5.ROOT / "results/track_t" / f"t11_view1nm{tag}.json"
    while len(buf_x) < (16 if smoke else 2000):
        f = FACTORS[int(torch.randint(2, (1,), generator=g))]
        x, du, dv, dz, ok = synth_region(clean, f, g); tried += 1
        if ok:
            buf_x.append(x.half().cpu()); buf_y.append((du, dv, dz)); buf_f.append(f); kept += 1
    print(f"buffer filled: {kept} separable of {tried} candidates; {time.time()-t0:.0f}s", flush=True)
    for s in range(steps + 1):
        stop = until and datetime.now() >= until
        if s % every == 0 or s == steps or stop:
            r = evaluate(net, ev, final=(s == steps or stop))
            hist.append({"step": s, "s": round(time.time() - t0), "separable_share": kept / max(tried, 1), **r})
            print(f"step {s} {time.time()-t0:.0f}s\n    {fmt(r)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, t5.RUNS / f"t11_view1nm{tag}_{s}.pt")
            out.write_text(json.dumps({"history": hist}, indent=1))
        if s == steps or stop:
            break
        for _ in range(64):                                             # refresh the buffer: 64 candidates per step (~2 % separable)
            f = FACTORS[int(torch.randint(2, (1,), generator=g))]
            x, du, dv, dz, ok = synth_region(clean, f, g); tried += 1
            if ok:
                kept += 1
                buf_x.append(x.half().cpu()); buf_y.append((du, dv, dz)); buf_f.append(f)
                if len(buf_x) > 16000:
                    buf_x.pop(0); buf_y.pop(0); buf_f.pop(0)
        j = torch.randint(len(buf_x), (16,), generator=g).tolist()
        fs = [FACTORS[int(torch.randint(2, (1,), generator=g))] for _ in range(16)]
        xs = [buf_x[q].to(DEV).float() for q in j]
        xs += [none_view(clean, fs[q], g, False) for q in range(8)] + [none_view(damaged, fs[8 + q], g, True) for q in range(8)]
        x = torch.stack(xs)
        px = torch.tensor([float(buf_f[q]) for q in j] + [float(v) for v in fs], device=DEV)
        u = torch.tensor([buf_y[q][0] for q in j] + [0.0] * 16); v = torch.tensor([buf_y[q][1] for q in j] + [0.0] * 16)
        z = torch.tensor([buf_y[q][2] for q in j], device=DEV)
        t, _ = t5.target(u, v)
        t[16:] = t9.NONE
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, zh = net(x, px)
        loss = F.cross_entropy(lo.float(), t.to(DEV)) + 0.5 * F.smooth_l1_loss(zh.float()[:16], z)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sch.step()
    print("finished", flush=True)


if __name__ == "__main__":
    self_check()
    until = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    if "smoke" in sys.argv:
        main(60, until, True)
        print("all checks passed")
    elif "run" in sys.argv:
        main(60000, until, False)
