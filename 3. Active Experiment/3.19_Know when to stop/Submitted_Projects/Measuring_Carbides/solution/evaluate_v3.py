"""Evaluate v3 (v2 + full-dataset training images) and v2 itself, for one random seed.

Post-hoc, like v2: designed after v1's and v2's held-out numbers were seen. The plan was
written down before any v3 run (V3_PLAN.md).

  --variant v2  exactly v2: trained on the starter's 1024 px crops of the 8 training
                regions (seed 0 reproduces v2 up to GPU vs MPS arithmetic).
  --variant v3  the same network, augmentation, iterations, bound and stop rule, but every
                model is trained on all labelled SE/BSE images of its training specimens in
                the full HCCI dataset (4 microscopes, 5/10/20 kV, full frames registered to
                the starter's Helios frame; see prepare_full.py). Every image of the
                held-out specimen is excluded, from every microscope and voltage.

What stays on the starter's 1024 px Helios NanoLab 10 kV crops in both variants: the
cross-specimen and spatial validation targets that calibrate the bound, the novelty
reference set, the training mean, and of course the held-out test regions.

Seeds: the calibration and final models of seed s use 100 s + {1, 2, 0}.
Outputs (same files as evaluate_v2.py) go to --out; crossfit rows also carry the
fraction and its reference, so seeds can be pooled into an ensemble afterwards.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import v2_unet as V2
import v4_encoders as V4
import v5_models as V5
from evaluate import SEEDS, SWEEP, TOLERANCE, label_set, simulate
from know_when_to_stop import START, STARTER, VIEWS, canon, cost_of, view_sets
from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, iou

if torch.cuda.is_available():
    V2.DEV = torch.device("cuda")
CROP = V2.CROP
# v4 options (V4_PLAN.md); the defaults reproduce v2/v3 exactly, random draws included.
CFG = dict(arch="scratch", weights=None, shift=False, frac_w=0.0)  # frac_w: v5 (V5_PLAN.md)
CS_EXTRA = {}  # v15 (V15_PLAN.md): cross-specimen calibration models also measure extras
ENC_LR, NEW_LR = 1e-4, 1e-3  # pretrained encoder / new first conv + decoder


def log(msg, t0=[time.time()]):
    print(f"[{time.time()-t0[0]:6.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ training ----


def train_items(items, seed, iters, log=None):
    """V2.train_unet with two changes that leave v2's random draws unchanged:
    regions may lack some views (only views present can be drawn), and the crop is cut
    before the 8-channel input is built (full frames would be slow otherwise)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if CFG["arch"] == "scratch":
        model = V2.UNet().to(V2.DEV)
        opt = torch.optim.AdamW(model.parameters(), V2.LR, weight_decay=1e-4)
        max_lr = V2.LR
    else:
        net = V5.ViTUNet if CFG["arch"] == "vitb14" else V4.PretrainedUNet
        model = net(CFG["weights"]).to(V2.DEV)
        opt = torch.optim.AdamW([{"params": list(model.encoder_parameters())},
                                 {"params": list(model.new_parameters())}],
                                ENC_LR, weight_decay=1e-4)
        max_lr = [ENC_LR, NEW_LR]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=iters, pct_start=0.1)
    others = [v for v in VIEWS if v != START]
    t0 = time.time()
    for it in range(iters):
        xb, yb = [], []
        for _ in range(V2.BATCH):
            views, label, rows = items[rng.integers(len(items))]
            keep = {START} | {v for v in others if v in views and rng.random() < 0.5}
            lab = label[rows]
            h, w = lab.shape
            S = V4.scale_window(h, w, CROP, rng) if CFG["shift"] else CROP
            r0, c0 = rng.integers(0, h - S + 1), rng.integers(0, w - S + 1)
            win = np.s_[r0:r0 + S, c0:c0 + S]
            x = V2.make_input({v: views[v][rows][win] for v in keep})
            y = lab[win].astype(np.float32)
            if S != CROP:
                x, y = V4.resize_to(x, y, CROP)
            k = rng.integers(4)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            x = V2.augment(np.ascontiguousarray(x), rng)
            if CFG["shift"]:
                x = V4.randconv(x, rng)
            xb.append(x)
            yb.append(np.ascontiguousarray(y))
        x = torch.from_numpy(np.stack(xb)).to(V2.DEV)
        y = torch.from_numpy(np.stack(yb))[:, None].to(V2.DEV)
        logit = model(x)
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
        if CFG["frac_w"]:  # v5: area-fraction term, |soft fraction - reference| per crop
            loss = loss + CFG["frac_w"] * (p.mean((1, 2, 3)) - y.mean((1, 2, 3))).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (it + 1) % 500 == 0:
            log(f"    iter {it+1}/{iters} loss {loss.item():.3f} ({time.time()-t0:.0f}s)")
    model.eval()
    return model


def fits(label, rows):
    h, w = label[rows].shape
    return h >= CROP and w >= CROP


def top_half(label):
    return slice(0, label.shape[0] // 2)


# ---------------------------------------------------------------- extras ----


def load_extras(folder: Path):
    """{specimen: [(views, label, region_id), ...]} from prepare_full.py output."""
    index = json.loads((folder / "index.json").read_text())
    out = {}
    for r in index["regions"]:
        z = np.load(folder / f"{r['region']}.npz")
        views = {v: z[v] for v in r["views"]}  # float16, cast when the input is built
        out.setdefault(r["specimen"], []).append((views, z["label"], r["region"]))
    return out


def measure_extras(model, nref, groups, folder, crops, log, variants=("crop", "full")):
    """V4_INSTRUMENT_PLAN.md test 1: frozen fold model on the held-out specimen's other
    acquisitions. Rows per (group, variant, view set); costs are added in the analysis."""
    rows = []
    for g in groups:
        z = np.load(folder / f"{g['region']}.npz")
        views = {v: z[v].astype(np.float32) for v in g["views"]}
        lab = z["label"].astype(bool)
        roi = f"{g['specimen']}_{g['kind']}_{g['key'][4]}"
        top, left, hh, ww = crops[roi]
        t, l, h, w = top // 2, left // 2, hh // 2, ww // 2
        H, W = lab.shape
        H32, W32 = H // 32 * 32, W // 32 * 32
        y0, x0 = (H - H32) // 2, (W - W32) // 2
        for variant, (ys, xs) in (("crop", (slice(t, t + h), slice(l, l + w))),
                                  ("full", (slice(y0, y0 + H32), slice(x0, x0 + W32)))):
            if variant not in variants:
                continue
            vw = {v: a[ys, xs] for v, a in views.items()}
            ref = float(lab[ys, xs].mean())
            sm = V2.SetMeasurer(model, nref, vw, alt=variant == "crop")
            for vs in view_sets():
                if not all(v in vw for v in vs):
                    continue
                m = sm(vs)
                rows.append(dict(group=g["region"], sem=g["sem"], voltage=g["voltage"],
                                 specimen=g["specimen"], roi=roi, variant=variant,
                                 views=label_set(vs), fraction=m.fraction, ref=ref,
                                 error_pp=100 * abs(m.fraction - ref),
                                 shape=f"{vw[START].shape[0]}x{vw[START].shape[1]}", **m.alt))
        log(f"  extras {g['region']}: crop BL err "
            f"{next(r['error_pp'] for r in rows if r['group'] == g['region'] and r['variant'] == 'crop' and r['views'] == START):.1f} pp")
    return rows


class Data:
    """Training items per variant. Validation and test always use the starter crops."""

    def __init__(self, variant, Vh, extras):
        self.variant, self.Vh, self.extras = variant, Vh, extras

    def items(self, regions, L, half=False):
        if self.variant == "v2":
            its = [(self.Vh[r["roi"]], L[r["roi"]],
                    top_half(L[r["roi"]]) if half else slice(None)) for r in regions]
        else:
            specs = sorted({r["specimen"] for r in regions})
            its = [(views, lab, top_half(lab) if half else slice(None))
                   for s in specs for views, lab, _ in self.extras[s]]
        kept = [it for it in its if fits(it[1], it[2])]
        return kept, len(its) - len(kept)


# --------------------------------------------------------------- calibrate ----


def calibrate(train_regions, Vh, L, data, seed, iters, log):
    """V2.calibrate with the training items supplied by `data` (variant)."""
    rows = []
    specs = sorted({r["specimen"] for r in train_regions})
    for held in specs:
        fit = [r for r in train_regions if r["specimen"] != held]
        val = [r for r in train_regions if r["specimen"] == held]
        items, skipped = data.items(fit, L)
        log(f"  calib cross-specimen: train {fit[0]['specimen']} ({len(items)} regions, "
            f"{skipped} too small) -> {held}")
        model = train_items(items, 100 * seed + 1, iters)
        nref = V2.NoveltyRef(model, V2.all_sets_inputs([Vh[r["roi"]] for r in fit]))
        for r in val:
            truth = float(L[r["roi"]].mean())
            sm = V2.SetMeasurer(model, nref, Vh[r["roi"]], alt=True)
            for vs in view_sets():
                m = sm(vs)
                rows.append(dict(kind="cross_specimen", roi=r["roi"], views=vs,
                                 fraction=m.fraction, truth=truth,
                                 err=abs(m.fraction - truth), nov=m.nov, tta=m.tta,
                                 band=m.band, spread=m.spread, **m.alt))
        if CS_EXTRA:  # v15: the same one-specimen model measures the other specimen's extras
            for x in measure_extras(model, nref, [g for g in CS_EXTRA["groups"]
                                                  if g["specimen"] == held],
                                    CS_EXTRA["folder"], CS_EXTRA["crops"], log, ("crop",)):
                CS_EXTRA["rows"].append({**x, "outer_fold": CS_EXTRA["fold"],
                                         "trained_on": fit[0]["specimen"]})
        del model
    items, skipped = data.items(train_regions, L, half=True)
    log(f"  calib spatial hold-out: top halves ({len(items)} regions, {skipped} too small)"
        " -> bottom halves of the starter crops")
    rois = [r["roi"] for r in train_regions]
    h = L[rois[0]].shape[0]
    top, bot = slice(0, h // 2), slice(h // 2, h)
    model = train_items(items, 100 * seed + 2, iters)
    nref = V2.NoveltyRef(model, V2.all_sets_inputs([Vh[r] for r in rois], top))
    for r in rois:
        truth = float(L[r][bot].mean())
        sm = V2.SetMeasurer(model, nref, Vh[r], bot)
        for vs in view_sets():
            m = sm(vs)
            rows.append(dict(kind="spatial_holdout", roi=r, views=vs,
                             fraction=m.fraction, truth=truth,
                             err=abs(m.fraction - truth), nov=m.nov, tta=m.tta,
                             band=m.band, spread=m.spread))
    del model
    A = np.array([[1.0, x["nov"], x["tta"] + x["band"] + x["spread"]] for x in rows])
    e = np.array([x["err"] for x in rows])
    b, _ = V2.nnls(A, e)
    ratios = np.sort([x["err"] / V2.raw(b, x["nov"], x["tta"] + x["band"] + x["spread"])
                      for x in rows])
    k = min(len(ratios), int(np.ceil(V2.CONFORMAL_LEVEL * (len(ratios) + 1))))
    q = float(ratios[k - 1])
    cs = [x for x in rows if x["kind"] == "cross_specimen"]
    err = {(x["roi"], x["views"]): x["err"] for x in cs}
    by = {r["roi"]: r for r in train_regions}
    cr = sorted({x["roi"] for x in cs})
    current, order, remaining = (START,), [], [v for v in VIEWS if v != START]
    while remaining:
        def gain(v):
            nxt = canon((*current, v))
            return (np.mean([err[(r, current)] - err[(r, nxt)] for r in cr])
                    / np.mean([cost_of(by[r], v) for r in cr]))
        best = max(remaining, key=gain)
        order.append(best)
        remaining.remove(best)
        current = canon((*current, best))
    return V2.Cal(b, q, order, rows)


# -------------------------------------------------------------------- main ----


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["v2", "v3"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=V2.ITERS)
    p.add_argument("--extras", type=Path, help="prepare_full.py output (v3)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", choices=["scratch", "resnet50", "vitb14"], default="scratch",
                   help="v4: resnet50 = MicroNet-pretrained ResNet-50 encoder (--weights)")
    p.add_argument("--weights", help="v4: encoder state dict (.pth)")
    p.add_argument("--shift", action="store_true", help="v4: RandConv + scale augmentation")
    p.add_argument("--frac-w", type=float, default=0.0,
                   help="v5: weight of the per-crop area-fraction L1 term (0 = off)")
    p.add_argument("--test-extras", type=Path,
                   help="V4_INSTRUMENT_PLAN.md: also measure the held-out specimen's "
                        "acquisitions in this prepare_full.py output (never trained on)")
    p.add_argument("--allow-replay-mismatch", action="store_true",
                   help="v6 rerun: log, instead of stopping on, a disagreement between the live "
                        "v2 stop-rule replay and its table replay (GPU nondeterminism at the "
                        "bound); the per-view-set tables are unaffected")
    p.add_argument("--bn-adapt", default="",
                   help="v8 (V8_PLAN.md): comma-separated BatchNorm prior weights; also record "
                        "test-time adapted fractions (fraction_bn<prior>) from the same model")
    p.add_argument("--alt-soft", action="store_true",
                   help="v10 (V10_PLAN.md): also record the soft fraction mean(p) (fraction_soft)")
    p.add_argument("--cs-extras", action="store_true",
                   help="v15 (V15_PLAN.md): the cross-specimen calibration models also measure the "
                        "other training specimen's extra acquisitions (crop); crossfit_extras.csv")
    a = p.parse_args()
    assert (a.arch != "scratch") == bool(a.weights), "--weights goes with a pretrained --arch"
    CFG.update(arch=a.arch, weights=a.weights, shift=a.shift, frac_w=a.frac_w)
    V2.BN_ADAPT = tuple(float(k) for k in a.bn_adapt.split(",")) if a.bn_adapt else ()
    if V2.BN_ADAPT:
        CFG.update(bn_adapt=list(V2.BN_ADAPT))
    V2.ALT_SOFT = a.alt_soft
    if a.alt_soft:
        CFG.update(alt_soft=True)
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    log(f"variant {a.variant} seed {a.seed} iters {a.iters} device {V2.DEV} config {CFG}")
    ds = Dataset(STARTER / "data" / "processed")
    Vh = {r["roi"]: {v: V2.prep_view(ds.image(r["roi"], v)) for v in VIEWS}
          for r in ds.regions}
    extras = load_extras(a.extras) if a.variant == "v3" else {}
    if extras:
        log("extra regions per specimen: " + ", ".join(f"{s} {len(x)}" for s, x in sorted(extras.items())))
    data = Data(a.variant, Vh, extras)
    tables, crossfit, folds_info, replay_rows = {}, [], [], []
    test_groups, extras_rows = [], []
    if a.test_extras:
        test_groups = json.loads((a.test_extras / "index.json").read_text())["regions"]
        crops = {r["roi"]: r["crop_yxhw"] for r in ds.regions}
        log(f"test extras: {len(test_groups)} acquisition groups")
    if a.cs_extras:  # v15 (V15_PLAN.md)
        assert a.test_extras, "--cs-extras needs --test-extras"
        CS_EXTRA.update(groups=test_groups, folder=a.test_extras, crops=crops, rows=[])
        CFG["cs_extras"] = True
    for held, train, test in ds.folds():
        log(f"fold {held}")
        assert held not in {r["specimen"] for r in train}
        L = {r["roi"]: V2.prep_label(ds.label(r["roi"])) for r in train}  # train only
        if CS_EXTRA:
            CS_EXTRA["fold"] = held
        cal = calibrate(train, Vh, L, data, a.seed, a.iters, log)
        log(f"  b={np.round(cal.b, 3).tolist()} q={cal.q:.2f} order={cal.order}")
        items, skipped = data.items(train, L)
        if a.variant == "v3":  # region ids are SEM__kV__specimen__kind__etching
            used = [rid for r in {x["specimen"] for x in train} for _, _, rid in extras[r]]
            assert all(rid.split("__")[2] != held for rid in used), held
        log(f"  final model on {len(items)} training regions ({skipped} too small)")
        model = train_items(items, 100 * a.seed, a.iters, log=log)
        nref = V2.NoveltyRef(model, V2.all_sets_inputs([Vh[r["roi"]] for r in train]))
        training_mean = float(np.mean([L[r["roi"]].mean() for r in train]))
        folds_info.append(dict(held_out=held, b=cal.b.tolist(), q=cal.q, order=cal.order,
                               training_mean=training_mean, n_train_regions=len(items)))
        for x in cal.rows:
            crossfit.append({**x, "outer_fold": held, "views": label_set(x["views"]),
                             "bound_pp": 100 * cal.q * V2.raw(
                                 cal.b, x["nov"], x["tta"] + x["band"] + x["spread"])})
        for r in test:
            sm = V2.SetMeasurer(model, nref, Vh[r["roi"]], alt=True)
            t, masks = {}, {}
            for vs in view_sets():
                m = sm(vs)
                masks[vs] = m.mask
                t[vs] = dict(views=vs, fraction=m.fraction, bound_pp=cal.bound_pp(m),
                             nov=m.nov, tta=m.tta, band=m.band, spread=m.spread,
                             cost=sum(cost_of(r, v) for v in vs), **m.alt)
            m, bound, acc, replay, trace = V2.run_policy(r, ds.image, model, nref, cal,
                                                         TOLERANCE)
            sim, sacc = simulate(t, cal.order, TOLERANCE)
            same = (np.isclose(m.fraction, sim["fraction"]) and acc == sacc
                    and np.isclose(replay.cost, sim["cost"]))
            if not same:
                assert a.allow_replay_mismatch, (r["roi"],)
                log(f"  replay mismatch {r['roi']}: live {m.fraction:.4f} accepted={acc} "
                    f"cost={replay.cost:.0f}, table {sim['fraction']:.4f} accepted={sacc} "
                    f"cost={sim['cost']:.0f}")
            truth = V2.prep_label(ds.label(r["roi"]))  # evaluator only, after decisions
            ref = float(ds.label(r["roi"]).mean())
            for vs in {(START,), sim["views"], tuple(VIEWS)}:
                np.save(OUT / "masks" / f"{r['roi']}__{label_set(vs)}.npy",
                        np.packbits(masks[vs]))
            for vs, row in t.items():
                row["iou"] = iou(masks[vs], truth)
                row["error_pp"] = 100 * abs(row["fraction"] - ref)
                row["ref"] = ref
            replay_rows.append(dict(roi=r["roi"], specimen=held, trace=trace,
                                    accepted=acc, requested=list(replay.requested),
                                    error_pp=100 * abs(m.fraction - ref), bound_pp=bound))
            tables[r["roi"]] = dict(held=held, table=t, cal=cal,
                                    training_mean=training_mean, ref=ref)
            log(f"  {r['roi']}: BL err {t[(START,)]['error_pp']:.1f} pp "
                f"bound {t[(START,)]['bound_pp']:.1f} nov {t[(START,)]['nov']:.2f} | "
                f"all4 err {t[tuple(VIEWS)]['error_pp']:.1f} | "
                f"policy {'+'.join(replay.requested)} acc={acc}")
        if test_groups:
            extras_rows += measure_extras(model, nref, [g for g in test_groups
                                                        if g["specimen"] == held],
                                          a.test_extras, crops, log)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []

    def add(policy, roi, row, accepted, fraction=None):
        info = tables[roi]
        f = row["fraction"] if fraction is None else fraction
        rows.append(dict(policy=policy, specimen=info["held"], roi=roi,
                         prediction_fraction=f, reference_fraction=info["ref"],
                         error_pp=100 * abs(f - info["ref"]),
                         iou=None if fraction is not None else row["iou"],
                         accepted=bool(accepted), cost_proxy=row["cost"],
                         requested=label_set(row["views"]), bound_pp=row["bound_pp"],
                         nov=row["nov"]))

    for roi, info in tables.items():
        t, order = info["table"], info["cal"].order
        add("training_mean", roi, t[(START,)], True, fraction=info["training_mean"])
        for vs in view_sets():
            add(f"fixed:{label_set(vs)}", roi, t[vs], True)
        for tol in SWEEP:
            row, acc = simulate(t, order, tol)
            add(f"stop_abstain@{tol:g}", roi, row, acc)
            row, _ = simulate(t, order, tol, force=True)
            add(f"stop_forced@{tol:g}", roi, row, True)

    by_fold = {}
    for roi, info in tables.items():
        by_fold.setdefault(info["held"], []).append(roi)
    head = {r["roi"]: r for r in rows if r["policy"] == "stop_forced@5"}
    random_rows = []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        for held, rois in by_fold.items():
            plans = [tuple(head[r]["requested"].split("+")) for r in rois]
            for roi, j in zip(rois, rng.permutation(len(rois))):
                row = tables[roi]["table"][canon(plans[j])]
                random_rows.append(dict(
                    policy=f"random_plan_seed{s}", specimen=held, roi=roi,
                    prediction_fraction=row["fraction"],
                    reference_fraction=tables[roi]["ref"], error_pp=row["error_pp"],
                    iou=row["iou"], accepted=True, cost_proxy=row["cost"],
                    requested=label_set(canon(plans[j])), bound_pp=row["bound_pp"],
                    nov=row["nov"]))

    summary = summarize(rows, TOLERANCE)
    rs = summarize(random_rows, TOLERANCE)
    summary["random_plan_20_seeds"] = dict(
        mae_pp_mean=float(np.mean([v["mae_pp"] for v in rs.values()])),
        mae_pp_min=float(np.min([v["mae_pp"] for v in rs.values()])),
        mae_pp_max=float(np.max([v["mae_pp"] for v in rs.values()])),
        cost_proxy_mean=float(np.mean([v["cost_proxy"] for v in rs.values()])))
    allt = [row for info in tables.values() for row in info["table"].values()]
    from scipy.stats import spearmanr
    rho = spearmanr([r["bound_pp"] for r in allt], [r["error_pp"] for r in allt])
    rho_n = spearmanr([r["nov"] for r in allt], [r["error_pp"] for r in allt])
    diagnostics = dict(
        variant=a.variant, seed=a.seed,
        heldout_measurements=len(allt),
        bound_coverage=float(np.mean([r["error_pp"] <= r["bound_pp"] for r in allt])),
        spearman_bound_vs_error=float(rho.statistic), spearman_p=float(rho.pvalue),
        spearman_novelty_vs_error=float(rho_n.statistic), nominal_level=0.8,
        folds=folds_info, iters=a.iters)

    def write(name, data_rows):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data_rows[0]))
            w.writeheader()
            w.writerows(data_rows)

    write("roi_results.csv", rows)
    write("random_plan_rows.csv", random_rows)
    write("crossfit_training.csv", crossfit)
    if extras_rows:
        write("extras_viewset_table.csv", extras_rows)
    if CS_EXTRA.get("rows"):
        write("crossfit_extras.csv", CS_EXTRA["rows"])
    write("heldout_viewset_table.csv", [
        dict(roi=roi, specimen=info["held"], views=label_set(vs),
             **{k: row[k] for k in ("fraction", "ref", "error_pp", "bound_pp", "nov",
                                    "tta", "band", "spread", "iou", "cost")},
             **{k: v for k, v in row.items() if k.startswith("fraction_")})
        for roi, info in tables.items() for vs, row in info["table"].items()])
    (OUT / "summary.json").write_text(json.dumps(
        dict(tolerance_pp=TOLERANCE, config=dict(variant=a.variant, seed=a.seed,
                                                 iters=a.iters, **CFG),
             policies=summary, diagnostics=diagnostics,
             replay_traces=replay_rows,
             cost_units="dwell_microseconds_times_registered_crop_pixels; not time or dose"),
        indent=2, default=str) + "\n")
    log(f"wrote {OUT}")
    for name in ["training_mean", "fixed:bse_low", "fixed:bse_low+bse_high",
                 "fixed:bse_low+se_low", "fixed:bse_low+bse_high+se_low+se_high",
                 "stop_forced@5", "stop_abstain@5", "stop_abstain@10"]:
        s = summary[name]
        print(f"{name:42s} MAE={s['mae_pp']}  cov={s['coverage']:.2f}  "
              f"wrong/all={s['wrong_stop_fraction_of_all']:.2f}  cost={s['cost_proxy']:.3g}")
    print("random plans:", summary["random_plan_20_seeds"])
    print("diagnostics:", {k: v for k, v in diagnostics.items() if k != "folds"})


if __name__ == "__main__":
    main()
