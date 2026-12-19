"""Track T: presence test from what t7 already outputs (supervisor 2026-12-16 15:52, step 2; no training).

    conda run -n microhack --no-capture-output python scratches/t8_presence.py

Score per window: peak probability of t7's shift distribution (and, as an alternative, minus its entropy). Positives: the real
separable double-tip windows of t7 (1,081; reported per pixel size). Negatives, all unseen by t7's training and from the same
thin scenes (fibres, rings, sparse kinds): stored tune / tune_sparse windows with the tip unchanged (class 0), blunted, fractured,
debris; and double-tip windows of the same scans as t7's real set that are NOT separable, split by the twin into "raised, not
separate" (> 1 nm change on >= 50 px but not separable: bulge, elongation, doubled edge) and "nothing" (< 50 px above 1 nm).
Reported: AUC per negative kind, and at the levels where 50 % / 80 % of the separable 5 nm windows are accepted, the share of each
negative kind accepted (false finds) and how many accepted separable windows are also placed within 5 nm.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5_synth_double as t5                                         # noqa: E402
import t7_separable as t7                                            # noqa: E402
from copilot import contracts as c                                   # noqa: E402
from copilot.learned import data                                     # noqa: E402
from copilot.official import datasets                                # noqa: E402

PER_KIND = 600


def non_separable(job):
    """Double-tip windows of one scan cut like t7's real set, kept when NOT separable, with their kind."""
    name, i = job
    lab = datasets.label(name, i)
    s = datasets.generate(lab)
    tw = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    _, t, _ = datasets._sim()
    sched = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    px, on = lab["pixel_size_nm"], lab["onset_line"]
    rng = np.random.default_rng([lab["seed"], 78])
    lo = max(on + 8, data.CONTEXT - 1)
    out = []
    for _ in range(6):
        if lo > datasets.N - 1:
            break
        L, c0 = int(rng.integers(lo, datasets.N)), int(rng.integers(0, datasets.N - data.WIDTH + 1))
        a = s["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        b = tw["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        lobe = c.TipParams.from_auburn(sched[L]).lobes[0]
        ncopy, nup = t7.copy_stats(torch.tensor(b)[None], torch.tensor(a)[None], [lobe.du_nm / px], [lobe.dv_nm / px])
        if bool(t7.separable(ncopy, nup)[0]):
            continue
        kind = "double tip, raised but not separate" if int(nup[0]) >= t7.MIN_COPY else "double tip, nothing changed"
        out.append((data.prepare(s["height_trace"], s["height_retrace"], L, c0), px, kind))
    return out


def stored(names, folders, cls, most, seed):
    paths = data.shards(names, folders)
    m = data.load_meta(paths)
    lst = np.array([p.name.rsplit("_", 1)[0] for p in paths])[m["shard"]]
    cat = np.array([datasets.label(l, int(e))["sample_category"] for l, e in zip(lst, m["entry"])])
    ok = np.flatnonzero((m["cls"] == cls) & np.isin(cat, t7.THIN) & (m["relief"] > 1.5))
    ok = np.sort(np.random.default_rng(seed).choice(ok, min(most, len(ok)), replace=False))
    return t5.read(paths, m, ok), torch.tensor(m["pixel"][ok], dtype=torch.float32)


def scores(net, x, px):
    pk, ne, am = [], [], []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = net(x[i:i + 64].to(t5.DEV).float(), px[i:i + 64].to(t5.DEV))[0].float()
            p = lo.softmax(1)
            pk.append(p.max(1).values.cpu()); ne.append((p * p.clamp(min=1e-12).log()).sum(1).cpu()); am.append(p.argmax(1).cpu())
    return torch.cat(pk).numpy(), torch.cat(ne).numpy(), torch.cat(am)


def auc(pos, neg):
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


if __name__ == "__main__":
    real, info = t7.real_eval(["tune", "tune_sparse", "train", "train_sparse"])
    net = t5.Net().to(t5.DEV)
    net.load_state_dict(torch.load(t5.RUNS / "t7_separable.pt", weights_only=True)["model"]); net.eval()
    sets = {}
    for cls, kind in ((0, "tip unchanged"), (1, "blunted"), (2, "fractured"), (4, "debris")):
        sets[kind] = stored(["tune", "tune_sparse"], [t5.W, t5.V], cls, PER_KIND, cls)
    scans = sorted({(s.rsplit("_", 1)[0], int(s.rsplit("_", 1)[1])) for s in real["scan"]})
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(non_separable, scans):
            rows += r
    for kind in ("double tip, raised but not separate", "double tip, nothing changed"):
        sel = [r for r in rows if r[2] == kind][:PER_KIND]
        sets[kind] = (torch.from_numpy(np.stack([r[0] for r in sel])), torch.tensor([r[1] for r in sel], dtype=torch.float32))
    pk, ne, am = scores(net, real["x"], real["px"])
    pu, pv = (am % t5.NX - t5.NX // 2) * t5.BIN, (am // t5.NX - t5.NY // 2) * t5.BIN
    placed = (torch.hypot(pu - real["du"], pv - real["dv"]) <= 5).numpy()
    five = (real["px"] == 5.0).numpy()
    neg = {k: scores(net, x, p)[:2] for k, (x, p) in sets.items()}
    negpx = {k: p.numpy() for k, (x, p) in sets.items()}
    res = {"positives": {"separable 5 nm": int(five.sum()), "separable 1 nm": int((~five).sum())},
           "negatives": {k: [int(len(v[0])), int((negpx[k] == 5).sum())] for k, v in neg.items()}}
    for si, sname in ((0, "peak probability"), (1, "minus entropy")):
        s = (pk, ne)[si]
        r = {"auc_vs_separable_5nm": {k: auc(s[five], v[si][negpx[k] == 5]) for k, v in neg.items()},
             "auc_vs_separable_1nm": {k: auc(s[~five], v[si][negpx[k] == 1]) for k, v in neg.items()}}
        for acc in (0.5, 0.8):
            lvl = float(np.quantile(s[five], 1 - acc))
            r[f"accept {acc:.0%} of separable 5 nm"] = {
                "level": lvl, "separable 1 nm accepted": float((s[~five] >= lvl).mean()),
                "accepted separable placed within 5 nm (5 nm / 1 nm)": [float(placed[five & (s >= lvl)].mean()),
                                                                          float(placed[~five & (s >= lvl)].mean()) if (~five & (s >= lvl)).any() else None],
                "false finds (all / 5 nm / 1 nm windows)": {k: [float((v[si] >= lvl).mean()), float((v[si][negpx[k] == 5] >= lvl).mean()),
                                                               float((v[si][negpx[k] == 1] >= lvl).mean())] for k, v in neg.items()}}
        res[sname] = r
        print(f"== {sname}\nAUC vs separable 5 nm: " + ", ".join(f"{k} {v:.2f}" for k, v in r["auc_vs_separable_5nm"].items()), flush=True)
        print("AUC vs separable 1 nm: " + ", ".join(f"{k} {v:.2f}" for k, v in r["auc_vs_separable_1nm"].items()), flush=True)
        for acc in (0.5, 0.8):
            q = r[f"accept {acc:.0%} of separable 5 nm"]
            print(f"accept {acc:.0%} of separable 5 nm (level {q['level']:.3f}): separable 1 nm accepted {q['separable 1 nm accepted']:.0%}; "
                  f"placed among accepted {q['accepted separable placed within 5 nm (5 nm / 1 nm)']}; false finds all/5nm/1nm: " +
                  "; ".join(f"{k} {a:.0%}/{b:.0%}/{cc:.0%}" for k, (a, b, cc) in q["false finds (all / 5 nm / 1 nm windows)"].items()), flush=True)
    print("set sizes:", res["positives"], res["negatives"], flush=True)
    (t5.ROOT / "results/track_t/t8_presence.json").write_text(json.dumps(res, indent=1))
