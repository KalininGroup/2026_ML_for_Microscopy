"""Track T, t12: second apex on the demo scene's own kind (spikes and pillars, 512 x 512 px at 1 nm), for track B's live panel gate.
Runs on any PC with the repo and the `microhack` env: scenes are simulated here, weights start from the repo's second_apex.pt (t7).

    python scratches/t12_demo_kind.py smoke
    python scratches/t12_demo_kind.py run --until 2026-12-17T06:30 [--workers 4] [--runs F:/track_t]   # weights folder

Training scenes: `copilot.mcp.real.real_scene` seeds 2000 onwards (track B's test seeds 500-547 and the classical route's 400-423 are
never used). Per seed one of: double tip `double_tip(seed)` from line 200 on, with its exact twin (same seed and scan, nominal tip
throughout: identical noise, checked); a fresh scan (scan 1, nominal tip); a blunt scan (scan 0, default blunt tip from line 200).
Views as t11 (`t11_view1nm.view`, f = 2 or 4, rows padded at the top early in the scan), newest line L from 216 to 511.
Labels: double-tip view -> shift (du, dv, recess of `double_tip(seed)`) if the second apex raises the trace by > 1 nm on >= 50 f pixels
inside the view's lines (twin difference), else "no second apex"; fresh and blunt -> "no second apex". Batch 32: 16 double, 8 fresh,
8 blunt; random flip (columns reversed, trace / retrace swapped, du negated). Model: t9's head (shift bins + "no second apex") on
second_apex.pt (t7), lr 1e-4, up to 40,000 steps or --until. Held in RAM: about 1 MB per scan (fp16 trace, retrace; twin trace).
Tests: track B's gate (seeds 500-547; double / blunt / fresh; alarm at 200; the first four answers at lines 216, 232, 248, 264; view 2x
and 4x): present, shift within 5 nm, wrongly present (gate: at most 1 of 48 each for blunt and fresh); and t11's real separable 1 nm
windows (organisers' scenes) as a reference for generality.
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import t5_synth_double as t5                                         # noqa: E402
import t9_overnight as t9                                            # noqa: E402
from t11_view1nm import view                                         # noqa: E402
from copilot import contracts as c                                   # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parents[1]
FACTORS = (2, 4)
ANSWERS = (216, 232, 248, 264)
MODEL = ROOT / "copilot/learned/models/second_apex.pt"


def record_scan(world, n=512):
    recs = [world.step() for _ in range(n)]
    return (np.stack([r.height_trace for r in recs]).astype(np.float16), np.stack([r.height_retrace for r in recs]).astype(np.float16))


def scene_job(job):
    """(kind, seed) -> dict with trace, retrace (float16, 512 x 512), twin trace for double tips, shift label."""
    from copilot.mcp.real import double_tip, real_scene
    kind, sd = job
    if kind == "double":
        tip = double_tip(sd)
        tr, rt = record_scan(real_scene(seed=sd, tip_after=tip)(0))
        tw, _ = record_scan(real_scene(seed=sd, tip_after=c.NOMINAL_TIP)(0))
        lob = tip.lobes[0]
        return dict(kind=kind, seed=sd, tr=tr, rt=rt, tw=tw, du=lob.du_nm, dv=lob.dv_nm, dz=lob.recess_nm)
    if kind == "fresh":
        tr, rt = record_scan(real_scene(seed=sd)(1))
    else:
        tr, rt = record_scan(real_scene(seed=sd)(0))
    return dict(kind=kind, seed=sd, tr=tr, rt=rt)


def build(seeds, workers):
    jobs = [(("double", "double", "fresh", "blunt")[k % 4], s) for k, s in enumerate(seeds)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(scene_job, jobs))


def raised(sc, L, f):
    """Pixels raised by > 1 nm by the second apex within the view's lines (twin difference)."""
    lo = max(L - 128 * f + 1, 0)
    d = sc["tr"][lo:L + 1].astype(np.float32) - sc["tw"][lo:L + 1].astype(np.float32)
    return int((d > 1.0).sum())


def sample(sc, L, f, flip):
    x = view(sc["tr"].astype(np.float32), sc["rt"].astype(np.float32), L, f)
    du, dv = sc.get("du", 0.0), sc.get("dv", 0.0)
    has = sc["kind"] == "double" and raised(sc, L, f) >= 50 * f
    if flip:
        x = x[[1, 0], :, ::-1].copy()
        du = -du
    return x, du, dv, sc.get("dz", 0.0), has


def gate(net, seeds_runs, f):
    """Track B's test on prepared runs: per kind, scans with present in the first four answers, and (double) shift within 5 nm."""
    xs, meta = [], []
    for sc in seeds_runs:
        for L in ANSWERS:
            xs.append(view(sc["tr"].astype(np.float32), sc["rt"].astype(np.float32), L, f))
        meta.append(sc)
    lo = logits(net, torch.from_numpy(np.stack(xs)), torch.full((len(xs),), float(f)))
    a = lo.argmax(1).view(len(meta), 4)
    tab = {}
    for k, sc in enumerate(meta):
        fd, h, _ = t9.scores(a[k], torch.full((4,), sc.get("du", 0.0)), torch.full((4,), sc.get("dv", 0.0)))
        t = tab.setdefault(sc["kind"], [0, 0, 0])
        t[0] += 1; t[1] += int(fd.any()); t[2] += int(h.any())
    return {k: {"scans": v[0], "present": v[1], "shift_within_5nm": v[2] if k == "double" else None} for k, v in tab.items()}


@torch.no_grad()
def logits(net, x, px):
    net.eval()
    out = []
    for i in range(0, len(x), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out.append(net(x[i:i + 64].to(DEV).float(), px[i:i + 64].to(DEV))[0].float().cpu())
    net.train()
    return torch.cat(out)


def evaluate(net, ev, final):
    runs = ev["gate_final"] if final else ev["gate"]
    res = {f"gate, view {f}x": gate(net, runs, f) for f in FACTORS}
    if ev.get("real"):
        for f, d in ev["real"].items():
            fd, h, m = t9.scores(logits(net, d["x"], d["px"]).argmax(1), d["du"], d["dv"])
            res[f"real 1 nm separable (organisers' scenes), view {f}x"] = {"n": len(fd), "found": float(fd.mean()),
                                                                          "found_within_5nm": float(h.mean()), "mirrored": float(m.mean())}
    return res


def fmt(r):
    s = []
    for k, v in r.items():
        if k.startswith("gate"):
            s.append(f"{k}: " + "; ".join(f"{kk} present {vv['present']}/{vv['scans']}" +
                                          (f", shift right {vv['shift_within_5nm']}" if kk == "double" else "") for kk, vv in v.items()))
        else:
            s.append(f"{k}: {v['found_within_5nm']:.0%} (found {v['found']:.0%}, mir {v['mirrored']:.0%})")
    return "\n    ".join(s)


def gate_runs(seeds, workers):
    jobs = [(k, s) for s in seeds for k in ("double", "blunt", "fresh")]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(scene_job, jobs))


def self_check(workers):
    d = scene_job(("double", 2000))
    on = 200
    assert np.array_equal(d["tr"][:on], d["tw"][:on]), "twin differs before the change: not an exact twin"
    assert raised(d, 511, 2) > 0
    x, du, dv, dz, has = sample(d, 400, 2, True)
    assert x.shape == (2, 128, 512) and du == -d["du"]
    print(f"twin exact before the change; double tip du {d['du']:.1f} dv {d['dv']:.1f} nm; raised px at L=400, 2x view: "
          f"{raised(d, 400, 2)} -> label {'shift' if has else 'none'}", flush=True)


def main(steps, until, smoke, workers):
    torch.manual_seed(0)
    t0 = time.time()
    scenes = build(range(2000, 2000 + (16 if smoke else 1200)), workers)
    by = {k: [s for s in scenes if s["kind"] == k] for k in ("double", "fresh", "blunt")}
    print(f"training scenes: { {k: len(v) for k, v in by.items()} }; {time.time()-t0:.0f}s", flush=True)
    ev = {"gate": gate_runs(range(500, 502 if smoke else 512), workers)}
    ev["gate_final"] = ev["gate"] if smoke else gate_runs(range(500, 548), workers)
    if not smoke:
        import t11_view1nm as t11
        ev["real"] = t11.real_views(workers)[0]
    print(f"test: gate {len(ev['gate']) // 3} / {len(ev['gate_final']) // 3} seeds; {time.time()-t0:.0f}s", flush=True)
    net = t9.Net().to(DEV)
    sd = torch.load(MODEL, map_location="cpu", weights_only=True)["model"]
    missing = net.load_state_dict(t9.Net.adapt(sd), strict=False).missing_keys
    assert all(k.startswith("dense") for k in missing), missing
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    rng = np.random.default_rng(2)
    hist, every = [], (20 if smoke else 2500)
    tag = "_smoke" if smoke else ""
    out = ROOT / "results/track_t" / f"t12_demo_kind{tag}.json"
    runs = Path(sys.argv[sys.argv.index("--runs") + 1]) if "--runs" in sys.argv else t5.RUNS
    runs.mkdir(parents=True, exist_ok=True)
    for s in range(steps + 1):
        stop = until and datetime.now() >= until
        if s % every == 0 or s == steps or stop:
            r = evaluate(net, ev, final=(s == steps or stop))
            hist.append({"step": s, "s": round(time.time() - t0), **r})
            print(f"step {s} {time.time()-t0:.0f}s\n    {fmt(r)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, runs / f"t12_demo_kind{tag}_{s}.pt")
            out.write_text(json.dumps({"history": hist}, indent=1))
        if s == steps or stop:
            break
        xs, us, vs, zs, hs, fs = [], [], [], [], [], []
        for kind, n in (("double", 16), ("fresh", 8), ("blunt", 8)):
            for _ in range(n):
                sc = by[kind][rng.integers(len(by[kind]))]
                f = FACTORS[rng.integers(2)]
                x, du, dv, dz, has = sample(sc, int(rng.integers(216, 512)), f, bool(rng.random() < 0.5))
                xs.append(x); us.append(du); vs.append(dv); zs.append(dz); hs.append(has); fs.append(f)
        x = torch.from_numpy(np.stack(xs)).to(DEV)
        px = torch.tensor(fs, dtype=torch.float32, device=DEV)
        t, _ = t5.target(torch.tensor(us, dtype=torch.float32), torch.tensor(vs, dtype=torch.float32))
        has = torch.tensor(hs)
        t = torch.where(has, t, torch.full_like(t, t9.NONE)).to(DEV)
        z = torch.tensor(zs, dtype=torch.float32, device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            lo, zh = net(x, px)
        hd = has.to(DEV)
        loss = F.cross_entropy(lo.float(), t) + (0.5 * F.smooth_l1_loss(zh.float()[hd], z[hd]) if hd.any() else 0.0)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sch.step()
    print("finished", flush=True)


if __name__ == "__main__":
    torch.backends.mha.set_fastpath_enabled(False)                      # GPU and CPU agree (track B's finding)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    self_check(workers)
    until = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    if "smoke" in sys.argv:
        main(60, until, True, workers)
        print("all checks passed")
    elif "run" in sys.argv:
        main(40000, until, False, workers)
