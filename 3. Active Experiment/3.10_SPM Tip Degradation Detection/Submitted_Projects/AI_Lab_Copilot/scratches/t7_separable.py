"""Track T: the users' reopened double-tip run (supervisor 2026-12-16 14:02): train AND test on separable cases only.

    conda run -n microhack --no-capture-output python scratches/t7_separable.py smoke   # checks + 40 steps
    conda run -n microhack --no-capture-output python scratches/t7_separable.py run     # 15,000 steps

Separable window (one rule for synthetic and real windows, trace channel): D = image with the second apex minus the same
image without it (real: the clean twin, same label with degradation_class 0, same seeds and noise, checked in
scratches/t7_twin_check.py; synthetic: before and after the synthesis). Raised pixels: D > 1 nm. Copy pixels: raised AND
the clean image there within 0.5 nm of its row's 20th percentile (background), i.e. the copy stands on background, not on
the object's own flank. Separable: >= 50 copy pixels and copy pixels >= 3/4 of the raised pixels (a wide object passes exactly half: the growth past
its edge beyond d/2).
Scenes: linear_fibers, circular_fibers and the four sparse kinds (blobs, shapes, strands, mixed); beads, pores, bacteria and
gratings are left out. Second apex from the organisers' range: distance U(5, 40) nm, any direction, dz U(0, 3) nm, maximum
rule, sign as the simulator (t5). Training: clean windows (class 0, relief > 1.5 nm) of train / train_sparse (windows/,
windows_v2/) of those scenes, scans with a double tip excluded entirely; candidates drawn 4 x the batch, separable ones kept.
Model and training as t5 (t3_doubletip backbone, lr 1e-4, 15,000 steps, batch 32, offset in 2.5 nm bins, dz regressed; second
apex sharp). No correlation layer (see the message file). Eval: (a) synthetic separable windows from tune / tune_sparse clean
windows of those scenes (fixed seed); (b) real separable windows cut from the tune / tune_sparse double-tip scans of those
scenes, at most 6 per scan; in the run also from the train / train_sparse double-tip scans (excluded from the training pool,
which only takes clean windows of scans without a double tip). Mark (supervisor): (b) >= 40 % within 5 nm, mirrored <= 5 %.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
from copilot import contracts as c                                   # noqa: E402
from copilot.learned import data                                     # noqa: E402
from copilot.official import datasets                                # noqa: E402

THIN = ("linear_fibers", "circular_fibers", "sparse_blobs", "sparse_shapes", "sparse_strands", "sparse_mixed")
RAISE, BACK, MIN_COPY, PER_SCAN = 1.0, 0.5, 50, 6
DEV = t5.DEV


def copy_stats(x0, x, du, dv):
    """x0, x (B, H, W) clean and with the second apex (same frame, trace channel), shift du, dv (B,) in pixels ->
    (copy pixels, raised pixels) (B,). Copy pixel: raised by > RAISE, the clean image is background there AND halfway back
    along the shift (p - d/2), i.e. background separates the copy from its object."""
    d = x - x0
    b = torch.quantile(x0.float(), 0.2, dim=2, keepdim=True)
    back = (x0 - b) < BACK
    mid = torch.stack([torch.roll(back[k], (int(round(float(dv[k]) / 2)), int(round(float(du[k]) / 2))), (0, 1))
                       for k in range(len(x0))])
    up = d > RAISE
    cp = up & back & mid
    return cp.flatten(1).sum(1), up.flatten(1).sum(1)


def separable(ncopy, nup):
    return (ncopy >= MIN_COPY) & (4 * ncopy >= 3 * nup)


def synthesise(x, px, g, flip=True, counts=False):
    """As t5.synthesise, plus the separability of each sample (computed before the median removal and the flip)."""
    B = len(x)
    u = lambda *s: torch.rand(*s, generator=g, device="cpu")
    dist, ang, dz = 5 + 35 * u(B), 2 * np.pi * u(B), 3 * u(B)
    dup = (dist * torch.cos(ang) / px.cpu()).round().long()
    dvp = (dist * torch.sin(ang) / px.cpu()).round().long()
    out = x.clone()
    for k in range(B):
        du, dv = int(dup[k]), int(dvp[k])
        r0 = int(u(1) * (128 - abs(dv) - 8 + 1))
        sh = torch.full_like(x[k], -1e4)
        rs, re = max(r0, dv), min(128, 128 + dv)
        cs, ce = max(0, du), min(512, 512 + du)
        if rs < re and cs < ce:
            sh[:, rs:re, cs:ce] = x[k, :, rs - dv:re - dv, cs - du:ce - du]
        out[k, :, r0:] = torch.maximum(x[k, :, r0:], sh[:, r0:] - float(dz[k]))
    ncopy, nup = copy_stats(x[:, 0], out[:, 0], dup, dvp)
    ok = separable(ncopy, nup).cpu()
    out = out - out.median(dim=3, keepdim=True).values
    du, dv = dup.float() * px.cpu(), dvp.float() * px.cpu()
    if flip:
        f = u(B) < 0.5
        out[f] = out[f].flip(-1)[:, [1, 0]]
        du = torch.where(f, -du, du)
    return (out, du.to(x.device), dv.to(x.device), dz.to(x.device), ok) + ((nup.cpu(),) if counts else ())


def clean_pool(names, folders, most, seed):
    paths = data.shards(names, folders)
    m = data.load_meta(paths)
    lst = np.array([p.name.rsplit("_", 1)[0] for p in paths])[m["shard"]]
    labs = {(l, e): datasets.label(l, int(e)) for l, e in set(zip(lst, m["entry"]))}
    cat = np.array([labs[(l, e)]["sample_category"] for l, e in zip(lst, m["entry"])])
    dbl = np.array([labs[(l, e)]["degradation_class"] == 3 for l, e in zip(lst, m["entry"])])
    ok = np.flatnonzero((m["cls"] == 0) & (m["relief"] > 1.5) & np.isin(cat, THIN) & ~dbl)
    if len(ok) > most:
        ok = np.sort(np.random.default_rng(seed).choice(ok, most, replace=False))
    n_scans = len(set(zip(lst[ok], m["entry"][ok])))
    return t5.read(paths, m, ok), torch.tensor(m["pixel"][ok], dtype=torch.float32), cat[ok], n_scans


def synth_eval(xs, ps, cats, n, seed):
    """n separable synthetic windows from the clean pool (fixed seed); the pool is passed up to 12 times with fresh second
    apexes, so a clean window can appear with several different shifts."""
    g = torch.Generator().manual_seed(seed)
    keep, tried = {k: [] for k in ("x", "px", "du", "dv", "dz", "cat")}, 0
    order = torch.cat([torch.randperm(len(xs), generator=g) for _ in range(12)])
    for i in range(0, len(order), 64):
        j = order[i:i + 64]
        x, du, dv, dz, ok = synthesise(xs[j].to(DEV).float(), ps[j], g)
        tried += len(j)
        for k, v in (("x", x.half().cpu()), ("px", ps[j]), ("du", du.cpu()), ("dv", dv.cpu()), ("dz", dz.cpu())):
            keep[k].append(v[ok])
        keep["cat"] += [cats[q] for q, o in zip(j.tolist(), ok.tolist()) if o]
        if sum(len(v) for v in keep["px"]) >= n:
            break
    out = {k: (torch.cat(v)[:n] if k != "cat" else np.array(v[:n])) for k, v in keep.items()}
    return out, tried


def real_scan(job):
    """Separable windows of one double-tip scan, cut after the onset and checked against its clean twin."""
    name, i = job
    lab = datasets.label(name, i)
    if lab["degradation_class"] != 3 or lab["sample_category"] not in THIN:
        return None
    s = datasets.generate(lab)
    tw = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    _, t, _ = datasets._sim()
    sched = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    px, on = lab["pixel_size_nm"], lab["onset_line"]
    rng = np.random.default_rng([lab["seed"], 77])
    lo = max(on + 8, data.CONTEXT - 1)
    found, tried = [], 0
    for _ in range(40):
        if len(found) >= PER_SCAN or lo > datasets.N - 1:
            break
        L, c0 = int(rng.integers(lo, datasets.N)), int(rng.integers(0, datasets.N - data.WIDTH + 1))
        tried += 1
        a = s["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        b = tw["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        lobe = c.TipParams.from_auburn(sched[L]).lobes[0]
        ncopy, nup = copy_stats(torch.tensor(b)[None], torch.tensor(a)[None], [lobe.du_nm / px], [lobe.dv_nm / px])
        if not bool(separable(ncopy, nup)[0]):
            continue
        found.append((data.prepare(s["height_trace"], s["height_retrace"], L, c0), px, lobe.du_nm, lobe.dv_nm, lobe.recess_nm,
                      lab["sample_category"], int(ncopy[0]), f"{name}_{i}", L, c0))
    return name, i, found, tried


def real_eval(names, workers=6):
    jobs = [(n, i) for n in names for i in range(datasets.LISTS[n]["n"])]
    jobs = [j for j in jobs if (l := datasets.label(*j))["degradation_class"] == 3 and l["sample_category"] in THIN]
    rows, scans, tried, per = [], 0, 0, {}
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(real_scan, jobs):
            if r is None:
                continue
            name, i, found, n = r
            tried += n
            per.setdefault(datasets.label(name, i)["sample_category"], [0, 0])[0] += 1
            if found:
                scans += 1
                per[found[0][5]][1] += 1
                rows += found
    d = dict(x=torch.from_numpy(np.stack([r[0] for r in rows])), px=torch.tensor([r[1] for r in rows], dtype=torch.float32),
             du=torch.tensor([r[2] for r in rows], dtype=torch.float32), dv=torch.tensor([r[3] for r in rows], dtype=torch.float32),
             dz=torch.tensor([r[4] for r in rows], dtype=torch.float32), cat=np.array([r[5] for r in rows]), scan=np.array([r[7] for r in rows]), line=np.array([r[8] for r in rows]), col=np.array([r[9] for r in rows]))
    info = {"double_tip_scans_of_these_scenes": len(jobs), "scans_with_a_separable_window": scans,
            "windows": len(rows), "candidate_windows_tried": tried, "per_scene_scans_total_and_with_window": per,
            "per_pixel_size_windows": {str(p): int((d["px"] == p).sum()) for p in (1.0, 5.0)}}
    return d, info


def evaluate(net, d):
    r = t5.evaluate(net, {**d, "cat": np.array(["x"] * len(d["px"]))})["no gratings"]
    by_px = {}
    for p in (1.0, 5.0):
        sel = (d["px"] == p).numpy()
        if sel.any():
            by_px[f"{p:g} nm/px"] = t5.evaluate(net, {k: (v[sel] if k != "cat" else np.array(["x"] * int(sel.sum())))
                                                    for k, v in d.items()})["no gratings"]
    return {"all": r, **by_px}


def fmt(r):
    return "; ".join(f"{k} n {v['n']}: within 5 nm {v['within_5nm']:.0%}, mirrored {v['mirrored']:.0%}, CE {v['ce']:.2f}, "
                     f"dz MAE {v['dz_mae']:.2f}" for k, v in r.items())


def self_check():
    # a thin line: shift 20 px across it -> separate copy; a wide band: shift 20 px inside it -> no separate copy
    x0 = torch.zeros(2, 128, 512)
    x0[0, :, 100:104] = 2.5
    x0[1, :, 100:200] = 2.5
    x = x0.clone()
    x[:, 40:, :] = torch.maximum(x0[:, 40:], torch.roll(x0, 20, 2)[:, 40:] - 0.5)
    ncopy, nup = copy_stats(x0, x, [20, 20], [0, 0])
    ok = separable(ncopy, nup)
    assert ok.tolist() == [True, False], (ncopy, nup)
    g = torch.Generator().manual_seed(0)
    xs = torch.zeros(64, 2, 128, 512)
    for k in range(64):
        xs[k, :, :, 100 + 5 * (k % 8):103 + 5 * (k % 8)] = 3.0
    out, du, dv, dz, ok = synthesise(xs.to(DEV), torch.ones(64), g)
    assert ok.float().mean() > 0.3, float(ok.float().mean())   # thin vertical lines: separable unless the shift runs along them
    print(f"separability rule: ok (thin line separable, wide band not; {int(ok.sum())} of 64 synthetic on thin lines)", flush=True)


def main(steps, most_train, n_eval, tag, real_names):
    torch.manual_seed(0)
    t0 = time.time()
    xs, ps, cats, n_scans = clean_pool(["train", "train_sparse"], [t5.W, t5.V], most_train, 0)
    probe = synthesise(xs[:512].to(DEV).float(), ps[:512], torch.Generator().manual_seed(9))[4]
    acc = float(probe.float().mean())
    print(f"train pool: {len(xs)} clean windows of thin scenes from {n_scans} scans; separable share of candidates {acc:.0%}; "
          f"{time.time()-t0:.0f}s", flush=True)
    ex, ep, ec, en = clean_pool(["tune", "tune_sparse"], [t5.W, t5.V], 20000, 1)
    synth, tried = synth_eval(ex, ep, ec, n_eval, 1)
    print(f"eval (a): {len(synth['px'])} separable synthetic windows of {tried} tried, from {en} tune scans; {time.time()-t0:.0f}s", flush=True)
    real, info = real_eval(real_names)
    print(f"eval (b): {json.dumps(info)}; {time.time()-t0:.0f}s", flush=True)
    net = t5.Net().to(DEV)
    sd = torch.load(t5.ROOT / "copilot/learned/models/t3_doubletip.pt", weights_only=True)
    sd = sd.get("model", sd)
    assert sorted(net.load_state_dict(sd, strict=False).missing_keys) == ["dz.bias", "dz.weight", "pos.bias", "pos.weight"]
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    g = torch.Generator().manual_seed(2)
    hist, every = [], max(steps // 5, 1)
    for s in range(steps + 1):
        if s % every == 0:
            ra, rb = evaluate(net, synth), evaluate(net, real)
            hist.append({"step": s, "s": round(time.time() - t0), "synthetic": ra, "real": rb})
            print(f"step {s} {time.time()-t0:.0f}s\n  (a) synthetic: {fmt(ra)}\n  (b) real:      {fmt(rb)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, t5.RUNS / f"t7_separable{tag}.pt")
        if s == steps:
            break
        xb, ub, vb, zb, pb = [], [], [], [], []
        while sum(len(v) for v in ub) < 32:
            i = torch.randint(len(xs), (128,))
            x, u, v, z, ok = synthesise(xs[i].to(DEV, non_blocking=True).float(), ps[i], g)
            okd = ok.to(DEV)
            xb.append(x[okd]); ub.append(u[okd]); vb.append(v[okd]); zb.append(z[okd]); pb.append(ps[i][ok])
        x, u, v, z, p = (torch.cat(a)[:32] for a in (xb, ub, vb, zb, pb))
        t, _ = t5.target(u, v)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, zh = net(x, p.to(DEV))
        loss = F.cross_entropy(lo.float(), t) + 0.5 * F.smooth_l1_loss(zh.float(), z)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sch.step()
    last = hist[-1]["real"]["all"]
    ces = [h["real"]["all"]["ce"] for h in hist]
    marks = {"real_within_5nm_ge_40": last["within_5nm"] >= .40, "real_mirrored_le_5": last["mirrored"] <= .05,
             "real_loss_falling": ces[-1] < ces[0], "synthetic_within_5nm": hist[-1]["synthetic"]["all"]["within_5nm"]}
    print("marks:", marks, flush=True)
    (t5.ROOT / "results/track_t" / f"t7_separable{tag}.json").write_text(
        json.dumps({"eval_b_info": info, "eval_a_tried": tried, "train_pool": len(xs), "train_scans": n_scans,
                    "separable_share_of_candidates": acc, "history": hist, "marks": marks}, indent=1))
    print("finished", flush=True)


if __name__ == "__main__":
    self_check()
    if "smoke" in sys.argv:
        main(40, 2000, 128, "_smoke", ["tune_sparse"])
        print("all checks passed")
    elif "run" in sys.argv:
        main(15000, 32000, 1500, "", ["tune", "tune_sparse", "train", "train_sparse"])
