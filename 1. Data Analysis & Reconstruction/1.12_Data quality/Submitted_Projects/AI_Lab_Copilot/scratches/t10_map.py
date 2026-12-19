"""Track T, t10: the map route on observable double tips (supervisor 2026-12-16 16:45, users' question). Runs on any PC with the
repo, the `microhack` env and the organisers' emulator: every window is simulated here, no data copy.

    python scratches/t10_map.py smoke                                   # checks + 60 steps on small sets (about 3 min)
    python scratches/t10_map.py run --until 2026-12-17T06:30 [--workers 6]

Model: the dense tip-map network (`TipNetDense`), start `copilot/learned/models/t3_doubletip.pt`, normal map output, no extra head.
Target map: the true tip of the window; for a double tip the second apex is drawn ONLY where the clean twin shows a change (> 1 nm on
>= 50 px: separable, bulge, edge); where it changes nothing the target is the single-apex tip. Synthetic second apexes (organisers'
range, t7 synthesis, sharp: cone with 2 nm radius) on clean windows, same rule. Loss as `copilot.learned.train.losses` for the dense
model, but the map term WITHOUT the dead zone: |drawn - true| uncut where the true map is above the relief limit (-relief), below it
only the overshoot of the drawn map is penalised (`union_l1` clamps both and gives a lobe that starts deep no gradient).
Mix per batch of 32: 12 synthetic, 6 real double-tip (train / train_sparse, first 80 %), 6 clean, 8 blunted / fractured / debris
after the onset (their true maps). lr 1e-4, up to 100,000 steps or --until.
Second lobe in a drawn map: a local maximum outside the centre pixel, at least -4 nm high, with a dip of >= 0.5 nm on the straight
path to the apex (a separate peak, not the flank of a wide apex). Found = such a peak exists; placed = within 5 nm of the true shift;
mirrored = within 5 nm of minus the shift. Test sets as t9 (tune / tune_sparse and the held-out last 20 % of the train lists, 12
windows per double-tip scan, kinds by the twin; unchanged / blunted / fractured / debris windows of tune lists; demo scene seeds 6 and
400-423). For the non-double windows also: how often the TRUE map has such a peak (debris tips do: a picked-up particle is a
separate bump), and the map error (bounded error as in training, against step 0 = t3_doubletip).
Marks (as t9): separable >= 40 % found and placed, mirrored <= 5 %; false lobes <= 5 % on unchanged, <= 10 % on each damage kind.
"""
import json
import math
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
import t7_separable as t7                                            # noqa: E402
import t9_overnight as t9                                            # noqa: E402
from copilot import contracts as c                                   # noqa: E402
from copilot.learned import data                                     # noqa: E402
from copilot.learned.tipnet import (KERNEL_HALF, PACK_LEN, TipNetDense, effective_radius, pack_tip,  # noqa: E402
                                    packed_to_render, render, union_l1)
from copilot.official import datasets                                # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).resolve().parents[1]
RUNS = data.DATA / "learned" / "runs"
HY, HX = KERNEL_HALF
LOBE0 = 4                                                            # first packed lobe slot


def relief_of(surface, L, c0, px):
    hy, hx = (math.ceil(h / px) for h in KERNEL_HALF)
    rows = slice(max(0, L - data.STRIPE + 1 - hy), min(datasets.N, L + hy + 1))
    cols = slice(max(0, c0 - hx), min(datasets.N, c0 + data.WIDTH + hx))
    return float(np.ptp(surface[rows, cols]))


def plain_windows(job):
    """Windows of one non-double scan by data.cut_entry: (x, packed tip, relief, cls, radius, px), relief > 1.5 nm;
    damaged scans: windows after the onset only."""
    name, i = job
    x, m = data.cut_entry((name, i))
    keep = [k for k in range(len(x)) if m["relief"][k] > 1.5 and (m["cls"][k] > 0 or datasets.label(name, i)["degradation_class"] == 0)]
    return [(x[k], np.asarray(m["tip"][k], np.float32), m["relief"][k], m["cls"][k], m["radius"][k], m["pixel"][k]) for k in keep]


def double_windows(job):
    """Double-tip windows with twin kinds and map targets: (x, packed tip (lobe only if observable), relief, 3, radius, px, kind, du, dv, scan)."""
    name, i, per = job
    lab = datasets.label(name, i)
    s = datasets.generate(lab)
    tw = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    _, t, _ = datasets._sim()
    sched = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    px, on = lab["pixel_size_nm"], lab["onset_line"]
    rng = np.random.default_rng([lab["seed"], 79])                  # same windows as t9.twin_windows
    lo = max(on + 8, data.CONTEXT - 1)
    out = []
    for _ in range(per):
        if lo > datasets.N - 1:
            break
        L, c0 = int(rng.integers(lo, datasets.N)), int(rng.integers(0, datasets.N - data.WIDTH + 1))
        a = s["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        b = tw["height_trace"][L - 127:L + 1, c0:c0 + 512].astype(np.float64)
        tip = c.TipParams.from_auburn(sched[L])
        lobe = tip.lobes[0]
        nc, nu = t7.copy_stats(torch.tensor(b)[None], torch.tensor(a)[None], [lobe.du_nm / px], [lobe.dv_nm / px])
        kind = t9.kind_of(int(nc[0]), int(nu[0]), lab["sample_category"])
        packed = np.asarray(pack_tip(tip), np.float32)
        if kind == "nothing":
            packed[LOBE0:] = 0
        out.append((data.prepare(s["height_trace"], s["height_retrace"], L, c0), packed, relief_of(s["true_surface"], L, c0, px), 3,
                    tip.effective_radius_nm, px, kind, lobe.du_nm, lobe.dv_nm, f"{name}_{i}"))
    return out


def collect(fn, jobs, workers):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(fn, jobs):
            rows += r
    return rows


def stack(rows, extra=False):
    d = dict(x=torch.from_numpy(np.stack([r[0] for r in rows])), tip=torch.from_numpy(np.stack([r[1] for r in rows])),
             relief=torch.tensor([r[2] for r in rows], dtype=torch.float32), cls=torch.tensor([int(r[3]) for r in rows]),
             radius=torch.tensor([r[4] for r in rows], dtype=torch.float32), px=torch.tensor([r[5] for r in rows], dtype=torch.float32))
    if extra:
        d.update(kind=np.array([r[6] for r in rows]), du=torch.tensor([r[7] for r in rows], dtype=torch.float32),
                 dv=torch.tensor([r[8] for r in rows], dtype=torch.float32), scan=np.array([r[9] for r in rows]))
    return d


def entries(names, cls, which, most, seed):
    js = [(n, i) for n in names for i in range(datasets.LISTS[n]["n"])
          if t9.part(n, i, which) and datasets.label(n, i)["degradation_class"] in cls]
    rng = np.random.default_rng(seed)
    return [js[k] for k in np.sort(rng.choice(len(js), min(most, len(js)), replace=False))]


def map_loss(pred, true, relief):
    """Bounded map error without the dead zone: uncut where the true map is above -relief; below it only the overshoot."""
    floor = -relief.view(-1, 1, 1).to(pred.dtype)
    up = true > floor
    err = torch.where(up, (pred - true).abs(), F.relu(pred - floor))
    count = (up | (pred > floor)).flatten(1).sum(1).clamp(min=1)
    return err.flatten(1).sum(1) / count


def second_lobe(K, px):
    """K (B, 2HY+1, 2HX+1) drawn maps (nm), px (B,) -> found (B,), du_nm, dv_nm (separate peak rule, see module doc)."""
    K = K.float()
    loc = (K == F.max_pool2d(K[:, None], 3, 1, 1)[:, 0]) & (K >= -4.0)
    loc[:, HY, HX] = False
    found = np.zeros(len(K), bool); du = np.zeros(len(K)); dv = np.zeros(len(K))
    ts = torch.linspace(0.15, 0.85, 8)
    for b in range(len(K)):
        cand = torch.nonzero(loc[b])
        if not len(cand):
            continue
        order = K[b][cand[:, 0], cand[:, 1]].argsort(descending=True)
        for q in order[:10]:
            y, x = int(cand[q, 0]), int(cand[q, 1])
            ys = (HY + ts * (y - HY)).round().long(); xs = (HX + ts * (x - HX)).round().long()
            path = K[b][ys, xs]
            inner = [(int(a), int(bb)) for a, bb in zip(ys, xs) if (int(a), int(bb)) not in ((y, x), (HY, HX))]
            if not inner:
                continue
            if float(min(K[b][a, bb] for a, bb in inner)) <= float(K[b, y, x]) - 0.5:
                found[b] = True; du[b] = (x - HX) * float(px[b]); dv[b] = (y - HY) * float(px[b])
                break
    return found, du, dv


@torch.no_grad()
def drawn(net, d):
    net.eval()
    out = []
    for i in range(0, len(d["x"]), 32):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out.append(net(d["x"][i:i + 32].to(DEV).float(), d["px"][i:i + 32].to(DEV))["kernel"].float().cpu())
    net.train()
    return torch.cat(out)


def evaluate(net, ev, final=False):
    res = {}
    d = ev["double"]
    f, du, dv = second_lobe(drawn(net, d), d["px"])
    hit = f & (np.hypot(du - d["du"].numpy(), dv - d["dv"].numpy()) <= 5)
    mir = f & (np.hypot(du + d["du"].numpy(), dv + d["dv"].numpy()) <= 5)
    for k in t9.KINDS:
        for p in (None, 1.0, 5.0):
            sel = (d["kind"] == k) & (np.ones(len(f), bool) if p is None else (d["px"] == p).numpy())
            if sel.any():
                res[f"{k} {'all' if p is None else f'{p:g} nm'}"] = {"n": int(sel.sum()), "found": float(f[sel].mean()),
                                                                    "found_within_5nm": float(hit[sel].mean()), "mirrored": float(mir[sel].mean())}
        if final and k == "separable" and (d["kind"] == k).any():
            res["separable all"]["range_95_over_scans"] = t9.boot(hit, mir, d["scan"], d["kind"] == k)
    for name, n in ev["negatives"].items():
        K = drawn(net, n)
        fn = second_lobe(K, n["px"])[0]
        true = render(*packed_to_render(n["tip"]), n["px"])
        five = (n["px"] == 5).numpy()
        res[f"false lobes: {name}"] = {"n": len(fn), "found": float(fn.mean()),
                                       "5 nm": float(fn[five].mean()) if five.any() else None,
                                       "1 nm": float(fn[~five].mean()) if (~five).any() else None,
                                       "lobe_in_true_map": float(second_lobe(true, n["px"])[0].mean()),
                                       "map_error_nm": float(union_l1(K, true, n["relief"]).mean())}
    dm = ev["demo"]
    f, du, dv = second_lobe(drawn(net, dm), dm["px"])
    res["demo scene"] = {"n": len(f), "found": float(f.mean()),
                         "found_within_5nm": float((f & (np.hypot(du - dm["du"].numpy(), dv - dm["dv"].numpy()) <= 5)).mean()),
                         "mirrored": float((f & (np.hypot(du + dm["du"].numpy(), dv + dm["dv"].numpy()) <= 5)).mean())}
    return res


def fmt(r):
    keys = ["separable all", "separable 5 nm", "separable 1 nm", "bulge all", "edge all", "nothing all"]
    s = "; ".join(f"{k} {r[k]['found_within_5nm']:.0%} (found {r[k]['found']:.0%}, mir {r[k]['mirrored']:.0%}, n {r[k]['n']})"
                  for k in keys if k in r)
    s += "\n    false lobes: " + "; ".join(f"{k[13:]} {v['found']:.0%} (true map {v['lobe_in_true_map']:.0%}, map error {v['map_error_nm']:.2f} nm)"
                                         for k, v in r.items() if k.startswith("false lobes"))
    v = r["demo scene"]
    return s + f"\n    demo scene: found {v['found']:.0%}, within 5 nm {v['found_within_5nm']:.0%}, mirrored {v['mirrored']:.0%} (n {v['n']})"


def self_check():
    from copilot.learned.tipnet import TipParams
    # the lobe finder: nominal tip -> no lobe; nominal + sharp apex 20 nm right, 1 nm lower -> found there; blunt tip -> no lobe
    nom = torch.tensor(pack_tip(TipParams()), dtype=torch.float32)[None]
    dbl = nom.clone(); dbl[0, LOBE0:LOBE0 + 8] = torch.tensor([1, 20, 0, 1.0, 2, 2, 0, 1])
    blunt = torch.tensor(pack_tip(TipParams(radius_nm=15.0)), dtype=torch.float32)[None]
    P = torch.cat([nom, dbl, blunt, dbl]); px = torch.tensor([1.0, 1.0, 1.0, 5.0])
    K = render(*packed_to_render(P), px)
    f, du, dv = second_lobe(K, px)
    assert f.tolist() == [False, True, False, True], f
    assert abs(du[1] - 20) <= 1 and abs(dv[1]) <= 1 and abs(du[3] - 20) <= 5, (du, dv)
    # the loss has no dead zone: a drawn map far below the floor where the true lobe stands still gets a gradient
    pred = K[0:1].clone().requires_grad_(True)
    map_loss(pred, K[1:2], torch.tensor([5.0])).sum().backward()
    assert pred.grad[0, HY, HX + 20].abs() > 0 and float(union_l1(K[0:1], K[1:2], torch.tensor([5.0]))) >= 0
    print("lobe finder and loss: ok", flush=True)


def main(steps, until, smoke, workers):
    torch.manual_seed(0)
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    k = 0.03 if smoke else 1.0
    tr = ["train", "train_sparse"]
    clean = stack(collect(plain_windows, entries(tr, (0,), "train", int(1500 * k), 0), workers))
    neg = stack(collect(plain_windows, entries(tr, (1, 2, 4), "train", int(1500 * k), 1), workers))
    real = stack(collect(double_windows, [(*j, 6) for j in entries(tr, (3,), "train", int(1440 * k), 2)], workers), extra=True)
    print(f"train: clean {len(clean['px'])}, blunted/fractured/debris {len(neg['px'])}, real double {len(real['px'])} "
          f"{ {q: int((real['kind'] == q).sum()) for q in t9.KINDS} }; {time.time()-t0:.0f}s", flush=True)
    te = ["tune", "tune_sparse", "train", "train_sparse"]
    ev = {"double": stack(collect(double_windows, [(*j, 12) for j in entries(te, (3,), "test", int(600 * k) or 1, 3)], workers), extra=True),
          "negatives": {}, "demo": t9.demo_set([6] if smoke else [6, *range(400, 424)])}
    for cls, name in ((0, "tip unchanged"), (1, "blunted"), (2, "fractured"), (4, "debris")):
        rows = collect(plain_windows, entries(["tune", "tune_sparse"], (cls,), "test", int(80 * k) or 2, 10 + cls), workers)
        ev["negatives"][name] = stack(rows[:600])
    print(f"test: double {len(ev['double']['px'])} {({q: int((ev['double']['kind'] == q).sum()) for q in t9.KINDS})}, "
          f"negatives { {n: len(v['px']) for n, v in ev['negatives'].items()} }, demo {len(ev['demo']['px'])}; {time.time()-t0:.0f}s", flush=True)
    net = TipNetDense().to(DEV)
    sd = torch.load(ROOT / "copilot/learned/models/t3_doubletip.pt", weights_only=True)
    net.load_state_dict(sd.get("model", sd))
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.05)
    g = torch.Generator().manual_seed(2)
    hist, every = [], (20 if smoke else 5000)
    tag = "_smoke" if smoke else ""
    out = ROOT / "results/track_t" / f"t10_map{tag}.json"
    for s in range(steps + 1):
        stop = until and datetime.now() >= until
        if s % every == 0 or s == steps or stop:
            r = evaluate(net, ev, final=(s == steps or stop))
            hist.append({"step": s, "s": round(time.time() - t0), **r})
            print(f"step {s} {time.time()-t0:.0f}s\n    {fmt(r)}", flush=True)
            if s:
                torch.save({"model": net.state_dict(), "step": s}, RUNS / f"t10_map{tag}_{s}.pt")
            out.write_text(json.dumps({"history": hist}, indent=1))
        if s == steps or stop:
            break
        i = torch.randint(len(clean["px"]), (12,))
        xs, du, dv, dz, _, nup = t7.synthesise(clean["x"][i].to(DEV).float(), clean["px"][i], g, counts=True)
        tip_s = clean["tip"][i].clone()
        obs = nup >= t7.MIN_COPY
        tip_s[obs, LOBE0:LOBE0 + 8] = torch.stack([torch.ones(int(obs.sum())), du.cpu()[obs], dv.cpu()[obs], dz.cpu()[obs],
                                                   2 * torch.ones(int(obs.sum())), 2 * torch.ones(int(obs.sum())),
                                                   torch.zeros(int(obs.sum())), torch.ones(int(obs.sum()))], 1)
        j = torch.randint(len(real["px"]), (6,)); n1 = torch.randint(len(clean["px"]), (6,)); n2 = torch.randint(len(neg["px"]), (8,))
        x = torch.cat([xs, real["x"][j].to(DEV).float(), clean["x"][n1].to(DEV).float(), neg["x"][n2].to(DEV).float()])
        tip = torch.cat([tip_s, real["tip"][j], clean["tip"][n1], neg["tip"][n2]]).to(DEV)
        px = torch.cat([clean["px"][i], real["px"][j], clean["px"][n1], neg["px"][n2]]).to(DEV)
        relief = torch.cat([clean["relief"][i], real["relief"][j], clean["relief"][n1], neg["relief"][n2]]).to(DEV)
        radius = torch.cat([clean["radius"][i], real["radius"][j], clean["radius"][n1], neg["radius"][n2]]).to(DEV)
        cls = torch.cat([torch.where(obs, 3, 0), real["cls"][j], clean["cls"][n1], neg["cls"][n2]]).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            o = net(x, px)
        true = render(*packed_to_render(tip), px)
        kl = map_loss(o["kernel"].float(), true, relief)
        rl = (torch.log(effective_radius(o["main"])) - torch.log(radius)).abs()
        cl = F.cross_entropy(o["cls"], cls, reduction="none")
        el = (o["log_err"] - torch.log(kl.detach() + 0.05)).abs()
        loss = (kl + 0.5 * rl + 0.2 * cl + 0.1 * el).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    print("finished", flush=True)


if __name__ == "__main__":
    self_check()
    until = datetime.fromisoformat(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else None
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    if "smoke" in sys.argv:
        main(60, until, True, 3)
        print("all checks passed")
    elif "run" in sys.argv:
        main(100000, until, False, workers)
