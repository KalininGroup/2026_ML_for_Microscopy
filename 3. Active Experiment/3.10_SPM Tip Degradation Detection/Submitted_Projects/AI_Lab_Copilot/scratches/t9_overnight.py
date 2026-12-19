"""Track T: overnight double-tip run with a "no second apex" answer (proposal 2026-12-16 16:30 in t-to-supervisor.md; starts only
after the supervisor's OK).

    conda run -n microhack --no-capture-output python scratches/t9_overnight.py smoke                 # checks + 60 steps
    conda run -n microhack --no-capture-output python scratches/t9_overnight.py run [--until ISO]     # 60,000 steps

Output: t7's 2,257 shift bins (2.5 nm, +-75 x +-45 nm) plus class NONE ("no second apex") in one softmax; height difference
regressed for windows with a shift label. Found = NONE is not the most likely class.
Labels from a with/without comparison (trace channel): a shift label where the second apex raises the image by > 1 nm on >= 50 px
(t7.MIN_COPY), else NONE. Kind (reporting only): separable (t7's rule), edge (raised, not separable, grating or pores scene), bulge
(raised, not separable, other scenes), nothing (NONE).
Training mix per batch of 32, all scenes: 13 synthetic second apexes on clean windows (organisers' range, t5/t7 synthesis), 6 real
double-tip windows of train / train_sparse labelled by their clean twin, 13 NONE windows (7 clean, 6 stored blunted / fractured /
debris). Clean windows: class 0, relief > 1.5 nm, scans without a double tip. Start: t7_separable.pt; lr 1e-4, 60,000 steps.
Evaluation (no scan of these in training): real double-tip windows of tune / tune_sparse and of the last 20 % of train / train_sparse
(held out), 12 per scan, per kind with their twin (pores and gratings always "edge"); stored
unchanged / blunted / fractured / debris windows; per pixel size; the demo scene (track B, `copilot.mcp.real.real_scene` with
`double_tip(seed)`, seeds 6 and 400-423, 1 nm). Marks (fixed in the proposal): real separable >= 40 % found AND within 5 nm,
mirrored <= 5 %; false finds <= 5 % on unchanged, <= 10 % on blunted, fractured, debris.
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
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
import t7_separable as t7                                            # noqa: E402
from copilot import contracts as c                                   # noqa: E402
from copilot.learned import data                                     # noqa: E402
from copilot.official import datasets                                # noqa: E402

NB = t5.NY * t5.NX
NONE = NB                                                            # index of "no second apex"
EDGE = ("grating", "pores")
DEV = t5.DEV
KINDS = ("separable", "bulge", "edge", "nothing")


class Net(t5.Net):
    def __init__(self):
        super().__init__()
        self.pos = nn.Linear(384, NB + 1)

    @staticmethod
    def adapt(sd):
        """t7 weights -> this head: shift rows copied, NONE row starts at zero weight and bias 0."""
        sd = dict(sd)
        w, b = sd["pos.weight"], sd["pos.bias"]
        if w.shape[0] == NB:
            sd["pos.weight"] = torch.cat([w, torch.zeros_like(w[:1])])
            sd["pos.bias"] = torch.cat([b, torch.zeros_like(b[:1])])
        return sd


def kind_of(ncopy, nup, cat):
    if int(nup) < t7.MIN_COPY:
        return "nothing"
    if cat in EDGE:                       # pores: the copy of the film edge fills holes from their bottom; never "separable"
        return "edge"
    if bool(t7.separable(torch.tensor([ncopy]), torch.tensor([nup]))[0]):
        return "separable"
    return "edge" if cat in EDGE else "bulge"


def twin_windows(job):
    """Double-tip windows of one scan with twin labels: (x, px, du, dv, dz, kind, scan, scene)."""
    name, i, per = job
    lab = datasets.label(name, i)
    s = datasets.generate(lab)
    tw = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    _, t, _ = datasets._sim()
    sched = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    px, on = lab["pixel_size_nm"], lab["onset_line"]
    rng = np.random.default_rng([lab["seed"], 79])
    lo = max(on + 8, data.CONTEXT - 1)
    out = []
    for _ in range(per):
        if lo > datasets.N - 1:
            break
        L, c0 = int(rng.integers(lo, datasets.N)), int(rng.integers(0, datasets.N - data.WIDTH + 1))
        a = s["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        b = tw["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        lobe = c.TipParams.from_auburn(sched[L]).lobes[0]
        ncopy, nup = t7.copy_stats(torch.tensor(b)[None], torch.tensor(a)[None], [lobe.du_nm / px], [lobe.dv_nm / px])
        out.append((data.prepare(s["height_trace"], s["height_retrace"], L, c0), px, lobe.du_nm, lobe.dv_nm, lobe.recess_nm,
                    kind_of(int(ncopy[0]), int(nup[0]), lab["sample_category"]), f"{name}_{i}", lab["sample_category"]))
    return out


HELD = 0.8                                # train / train_sparse entries from 80 % of the list on: test only, never trained on


def part(name, i, which):
    """which: 'train' (train lists below HELD), 'test' (tune lists, and train lists from HELD on)."""
    held = name.startswith("train") and i >= HELD * datasets.LISTS[name]["n"]
    return (not name.startswith("train") or held) if which == "test" else (name.startswith("train") and not held)


def twin_set(names, per, most_scans=None, workers=6, which="train"):
    jobs = [(n, i, per) for n in names for i in range(datasets.LISTS[n]["n"])
            if part(n, i, which) and datasets.label(n, i)["degradation_class"] == 3]
    if most_scans:
        jobs = jobs[:most_scans]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(twin_windows, jobs):
            rows += r
    kind = np.array([r[5] for r in rows])
    return dict(x=torch.from_numpy(np.stack([r[0] for r in rows])), px=torch.tensor([r[1] for r in rows], dtype=torch.float32),
                du=torch.tensor([r[2] for r in rows], dtype=torch.float32), dv=torch.tensor([r[3] for r in rows], dtype=torch.float32),
                dz=torch.tensor([r[4] for r in rows], dtype=torch.float32), kind=kind, scan=np.array([r[6] for r in rows]),
                cat=np.array([r[7] for r in rows]), shift=torch.from_numpy(kind != "nothing"))


def stored(names, cls, most, seed, exclude_double=False, relief=1.5):
    paths = data.shards(names, [t5.W, t5.V])
    m = data.load_meta(paths)
    lst = np.array([p.name.rsplit("_", 1)[0] for p in paths])[m["shard"]]
    labs = {(l, e): datasets.label(l, int(e)) for l, e in set(zip(lst, m["entry"]))}
    ok = (m["cls"] == cls) & (m["relief"] > relief)
    if exclude_double:
        ok &= np.array([labs[(l, e)]["degradation_class"] != 3 for l, e in zip(lst, m["entry"])])
    ok = np.flatnonzero(ok)
    ok = np.sort(np.random.default_rng(seed).choice(ok, min(most, len(ok)), replace=False))
    scan = np.array([f"{l}_{e}" for l, e in zip(lst[ok], m["entry"][ok])])
    return t5.read(paths, m, ok), torch.tensor(m["pixel"][ok], dtype=torch.float32), scan


def demo_set(seeds, every=32):
    """Windows of track B's demo scene with a double tip (1 nm, 512 x 512), from 40 lines after the change."""
    from copilot.mcp.real import double_tip, real_scene
    rows = []
    for sd in seeds:
        tip = double_tip(sd)
        make = real_scene(seed=sd, tip_after=tip)
        world = make(0)
        recs = [world.step() for _ in range(512)]
        tr = np.stack([r.height_trace for r in recs]); rt = np.stack([r.height_retrace for r in recs])
        lobe = tip.lobes[0]
        for L in range(240, 512, every):
            rows.append((data.prepare(tr, rt, L, 0), 1.0, lobe.du_nm, lobe.dv_nm, lobe.recess_nm))
    return dict(x=torch.from_numpy(np.stack([r[0] for r in rows])), px=torch.tensor([r[1] for r in rows], dtype=torch.float32),
                du=torch.tensor([r[2] for r in rows], dtype=torch.float32), dv=torch.tensor([r[3] for r in rows], dtype=torch.float32),
                dz=torch.tensor([r[4] for r in rows], dtype=torch.float32))


@torch.no_grad()
def predict(net, x, px):
    net.eval()
    out = []
    for i in range(0, len(x), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(net(x[i:i + 64].to(DEV).float(), px[i:i + 64].to(DEV))[0].float().argmax(1).cpu())
    net.train()
    return torch.cat(out)


def scores(a, du=None, dv=None):
    found = a != NONE
    if du is None:
        return found.numpy(), None, None
    b = a.clamp(max=NB - 1)
    pu, pv = (b % t5.NX - t5.NX // 2) * t5.BIN, (b // t5.NX - t5.NY // 2) * t5.BIN
    hit = found & (torch.hypot(pu - du, pv - dv) <= 5)
    mir = found & (torch.hypot(pu + du, pv + dv) <= 5)
    return found.numpy(), hit.numpy(), mir.numpy()


def evaluate(net, ev, final=False):
    res = {}
    d = ev["double"]
    a = predict(net, d["x"], d["px"])
    f, h, m = scores(a, d["du"], d["dv"])
    for k in KINDS:
        for p in (1.0, 5.0):
            sel = (d["kind"] == k) & (d["px"] == p).numpy()
            if sel.any():
                res[f"{k} {p:g} nm"] = {"n": int(sel.sum()), "found": float(f[sel].mean()), "found_within_5nm": float(h[sel].mean()),
                                         "mirrored": float(m[sel].mean())}
        sel = d["kind"] == k
        if sel.any():
            res[f"{k} all"] = {"n": int(sel.sum()), "found": float(f[sel].mean()), "found_within_5nm": float(h[sel].mean()),
                               "mirrored": float(m[sel].mean())}
            if final and k == "separable":
                res[f"{k} all"]["range_95_over_scans"] = boot(h, m, d["scan"], sel)
    for name, (x, px, scan) in ev["negatives"].items():
        f = scores(predict(net, x, px))[0]
        res[f"false finds: {name}"] = {"n": len(f), "found": float(f.mean()),
                                       "5 nm": float(f[(px == 5).numpy()].mean()), "1 nm": float(f[(px == 1).numpy()].mean())}
    if ev.get("demo"):
        dm = ev["demo"]
        f, h, m = scores(predict(net, dm["x"], dm["px"]), dm["du"], dm["dv"])
        res["demo scene"] = {"n": len(f), "found": float(f.mean()), "found_within_5nm": float(h.mean()), "mirrored": float(m.mean())}
    return res


def boot(h, m, scan, sel, n=4000):
    idx = {s: np.flatnonzero((scan == s) & sel) for s in np.unique(scan[sel])}
    keys = list(idx); rng = np.random.default_rng(0); v = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        v.append((h[pick].mean(), m[pick].mean()))
    v = np.array(v)
    return {"scans": len(keys), "found_within_5nm": np.percentile(v[:, 0], [2.5, 97.5]).round(3).tolist(),
            "mirrored": np.percentile(v[:, 1], [2.5, 97.5]).round(3).tolist()}


def fmt(r):
    keys = ["separable all", "separable 5 nm", "separable 1 nm", "bulge all", "edge all", "nothing all"]
    s = "; ".join(f"{k} {r[k]['found_within_5nm']:.0%} (found {r[k]['found']:.0%}, mir {r[k]['mirrored']:.0%}, n {r[k]['n']})"
                  for k in keys if k in r)
    s += "\n    false finds: " + "; ".join(f"{k[13:]} {v['found']:.0%} (5 nm {v['5 nm']:.0%}, 1 nm {v['1 nm']:.0%})"
                                         for k, v in r.items() if k.startswith("false finds"))
    if "demo scene" in r:
        v = r["demo scene"]
        s += f"\n    demo scene: found {v['found']:.0%}, within 5 nm {v['found_within_5nm']:.0%}, mirrored {v['mirrored']:.0%} (n {v['n']})"
    return s


def self_check():
    net = Net()
    sd = torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]
    sd = Net.adapt(sd)
    assert sd["pos.weight"].shape[0] == NB + 1 and float(sd["pos.weight"][NONE].abs().sum()) == 0
    net.load_state_dict(sd)
    a = torch.tensor([NONE, t5.target(torch.tensor([10.0]), torch.tensor([0.0]))[0][0], t5.target(torch.tensor([-10.0]), torch.tensor([0.0]))[0][0]])
    f, h, m = scores(a, torch.tensor([10.0, 10.0, 10.0]), torch.tensor([0.0, 0.0, 0.0]))
    assert f.tolist() == [False, True, True] and h.tolist() == [False, True, False] and m.tolist() == [False, False, True]
    assert kind_of(10, 20, "beads") == "nothing" and kind_of(100, 100, "beads") == "separable"
    assert kind_of(50, 100, "grating") == "edge" and kind_of(50, 100, "beads") == "bulge" and kind_of(100, 100, "pores") == "edge"
    assert part("train", 0, "train") and not part("train", 5999, "train") and part("train", 5999, "test") and part("tune", 3, "test")
    print("head, scoring and kinds: ok", flush=True)


def main(steps, until, smoke):
    torch.manual_seed(0)
    t0 = time.time()
    k = 0.05 if smoke else 1.0
    clean_x, clean_p, _ = stored(["train", "train_sparse"], 0, int(16000 * k), 0, exclude_double=True)
    negs = [stored(["train", "train_sparse"], cls, int(3000 * k), cls) for cls in (1, 2, 4)]
    neg_x, neg_p = torch.cat([n[0] for n in negs]), torch.cat([n[1] for n in negs])
    print(f"pools: clean {len(clean_x)}, blunted/fractured/debris {len(neg_x)}; {time.time()-t0:.0f}s", flush=True)
    real = twin_set(["train", "train_sparse"], 6, 40 if smoke else None)
    kinds = {q: int((real["kind"] == q).sum()) for q in KINDS}
    print(f"real double-tip training windows: {len(real['px'])} from {len(set(real['scan']))} scans, kinds {kinds}; {time.time()-t0:.0f}s", flush=True)
    ev = {"double": twin_set(["tune", "tune_sparse", "train", "train_sparse"], 12, 40 if smoke else None, which="test"),
          "negatives": {name: stored(["tune", "tune_sparse"], cls, 120 if smoke else 600, 10 + cls)
                        for cls, name in ((0, "tip unchanged"), (1, "blunted"), (2, "fractured"), (4, "debris"))},
          "demo": demo_set([6] if smoke else [6, *range(400, 424)])}
    ek = {q: int((ev["double"]["kind"] == q).sum()) for q in KINDS}
    print(f"eval: real double-tip {len(ev['double']['px'])} windows from {len(set(ev['double']['scan']))} test scans (tune + held-out train), kinds {ek}; "
          f"demo {len(ev['demo']['px'])} windows; {time.time()-t0:.0f}s", flush=True)
    net = Net().to(DEV)
    net.load_state_dict(Net.adapt(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    g = torch.Generator().manual_seed(2)
    hist, every = [], (20 if smoke else 5000)
    tag = "_smoke" if smoke else ""
    out = t5.ROOT / "results/track_t" / f"t9_overnight{tag}.json"
    for s in range(steps + 1):
        stop = until and datetime.now() >= until
        if s % every == 0 or s == steps or stop:
            r = evaluate(net, ev, final=(s == steps or stop))
            hist.append({"step": s, "s": round(time.time() - t0), **r})
            print(f"step {s} {time.time()-t0:.0f}s\n    {fmt(r)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, t5.RUNS / f"t9_overnight{tag}_{s}.pt")
            out.write_text(json.dumps({"history": hist}, indent=1))
        if s == steps or stop:
            break
        i = torch.randint(len(clean_x), (13,))
        xs, du, dv, dz, _, nup = t7.synthesise(clean_x[i].to(DEV).float(), clean_p[i], g, counts=True)
        syn_shift = nup >= t7.MIN_COPY                                   # raised > 1 nm on >= 50 px, else NONE
        j = torch.randint(len(real["px"]), (6,))
        n1 = torch.randint(len(clean_x), (7,)); n2 = torch.randint(len(neg_x), (6,))
        x = torch.cat([xs, real["x"][j].to(DEV).float(), clean_x[n1].to(DEV).float(), neg_x[n2].to(DEV).float()])
        x = x - x.median(dim=3, keepdim=True).values
        px = torch.cat([clean_p[i], real["px"][j], clean_p[n1], neg_p[n2]]).to(DEV)
        u = torch.cat([du.cpu(), real["du"][j], torch.zeros(13)]); v = torch.cat([dv.cpu(), real["dv"][j], torch.zeros(13)])
        z = torch.cat([dz.cpu(), real["dz"][j], torch.zeros(13)]).to(DEV)
        has = torch.cat([syn_shift.cpu(), real["shift"][j], torch.zeros(13, dtype=torch.bool)])
        t, _ = t5.target(u, v)
        t = torch.where(has, t, torch.full_like(t, NONE)).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, zh = net(x, px)
        hd = has.to(DEV)
        loss = F.cross_entropy(lo.float(), t) + 0.5 * (F.smooth_l1_loss(zh.float()[hd], z[hd]) if hd.any() else 0.0)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.); opt.step(); sch.step()
    print("finished", flush=True)


if __name__ == "__main__":
    self_check()
    until = None
    if "--until" in sys.argv:
        until = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1])
    if "smoke" in sys.argv:
        main(60, until, True)
        print("all checks passed")
    elif "run" in sys.argv:
        main(60000, until, False)
