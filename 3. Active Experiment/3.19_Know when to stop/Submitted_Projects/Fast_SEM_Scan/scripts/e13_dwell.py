"""E13: simulated dwell time for the fast BSE scan (exploratory, post hoc).

Choices fixed before the run: logs/e13_dwell_choices_before_run.md. Noise model: scripts/e13_dwell_sim.py.

Two stages, run in this order:

    .venv/Scripts/python.exe scripts/e13_dwell.py --stage validate   # training side only: fit, choose the family,
                                                                     # validate on the 24 inner cross-fit rows
    .venv/Scripts/python.exe scripts/e13_dwell.py --stage main       # only if validation passed: 12 held-out fields,
                                                                     # dwell grid x 3 realizations, outer seeds 0-2
    .venv/Scripts/python.exe scripts/e13_dwell_verify.py             # recomputes the main table from runs.csv

The validate stage never reads a label and never runs an outer model; the main stage refuses to run unless
validation.json says the overall test passed, and simulates only the etchant groups that passed. No probability map
is written; only fractions.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import e13_dwell_sim as sim  # noqa: E402
from ours.common import normalise_whole, resolve_fold  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
SEEDS = (0, 1, 2)
DWELLS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0)
REALIZATIONS = (0, 1, 2)
TAU_PP = 2.5
TOLERANCE_PP = 5.0
VAR_RATIO_RANGE = (0.8, 1.25)
ETCHANTS = ("Nital", "Vilella")
FAST, SLOW = "bse_low", "bse_high"
DATA = ROOT / "data" / "processed"
CACHE = ROOT / "cache" / "probs"
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "e13_dwell"


def etchant(roi: str) -> str:
    return "Nital" if roi.endswith("_Nital") else "Vilella"


def t_fast_of(region: dict) -> float:
    return round(float(region["views"][FAST]["dwell_s"]) * 1e6, 6)


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def cached_fraction(fold: str, seed: int, roi: str, view: str) -> float:
    meta = json.loads((CACHE / fold / f"seed{seed}" / "meta.json").read_text(encoding="utf-8"))
    return float(meta["entries"][f"{roi}__{view}"]["fraction_p50"])


class Segmenter:
    """One trained model; fraction = mean(p > 0.5) of the float16 TTA-mean map, as the cache."""

    def __init__(self, fold: str, seed: int):
        import torch

        from ours.predict import load_model

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, ck = load_model(RUNS / fold / f"seed{seed}" / "final.pt", self.dev)
        if ck["fold"] != fold or ck["seed"] != seed:
            raise SystemExit(f"checkpoint is {ck['fold']} seed {ck['seed']}, expected {fold} seed {seed}")
        self.trained_on = set(ck["config"]["training_rois"])
        self.fold, self.seed = fold, seed

    def fraction(self, image_u8: np.ndarray, roi: str) -> float:
        from ours.predict import tta_member_probs

        if roi in self.trained_on:
            raise SystemExit(f"refusing: {self.fold} seed {self.seed} was trained on {roi}")
        torch, dev = self.torch, self.dev

        def fn(inp):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                return self.model(inp)

        with torch.inference_mode():
            x = torch.from_numpy(normalise_whole(image_u8))[None, None].to(dev)
            m = tta_member_probs(fn, x, 4)[:, 0]
            f16 = m.mean(0).cpu().numpy().astype(np.float16)
        return float((f16.astype(np.float32) > 0.5).mean())

    def close(self) -> None:
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


# ---------------------------------------------------------------- stage 1: fit and validate (training side only)


def fit_models(ds: Dataset) -> tuple[dict, dict, dict]:
    """Per-field pair fits (images only, no label) and one pooled model per outer fold from its training fields.
    Returns (models: fold -> NoiseModel, pairs: roi -> (PairFit, r, mask, fit tuple), info: fold -> dict)."""
    regions = {r["roi"]: r for r in ds.regions}
    pairs = {}
    for roi, reg in sorted(regions.items()):
        slow, fast = ds.image(roi, SLOW), ds.image(roi, FAST)
        pf, r, mask, fit = sim.fit_pair(slow, fast, t_fast_of(reg))
        pairs[roi] = (pf, r, mask, fit)
        print(f"pair {roi:30s} shift ({pf.dy:+d},{pf.dx:+d}) peak {pf.peak:.3f} ok {pf.registered} "
              f"b {pf.b:.3f} R2 {pf.r2:.3f} mask {pf.n_mask}", flush=True)
    models, info = {}, {}
    for spec_name in SPECIMENS:
        fold = f"outer_{spec_name}"
        spec = resolve_fold(ds, fold)
        train = [roi for roi in spec.train_rois if pairs[roi][0].registered]
        dropped = sorted(set(spec.train_rois) - set(train))
        tf = {roi: t_fast_of(regions[roi]) for roi in train}
        model = sim.pooled_fit({roi: pairs[roi][0] for roi in train}, tf)
        # family choice: own dwell, one realization each, KS of residuals on the pair's mask
        ks = {fam: {} for fam in sim.FAMILIES}
        for roi in train:
            slow = ds.image(roi, SLOW)
            pf, r, mask, _ = pairs[roi]
            for fam in sim.FAMILIES:
                x = sim.simulate(slow, tf[roi], model, sim.rng_for(fold, roi, tf[roi], 0, "select"), fam)
                ks[fam][roi] = sim.ks(r[mask], x[mask].astype(np.float64) - slow[mask].astype(np.float64))
        mean_ks = {fam: float(np.mean(list(v.values()))) for fam, v in ks.items()}
        model.family = "gamma" if mean_ks["gamma"] < mean_ks["pg"] else "pg"
        # description only: the same fit on one etchant's training fields
        per_etchant = {}
        for et in ETCHANTS:
            sub = [roi for roi in train if etchant(roi) == et]
            if len(sub) >= 2:
                m_et = sim.pooled_fit({roi: pairs[roi][0] for roi in sub}, {roi: tf[roi] for roi in sub})
                per_etchant[et] = {"c0": m_et.c0, "c1": m_et.c1, "k0": m_et.k0, "k1": m_et.k1}
        models[fold] = model
        info[fold] = {"training_fields": train, "dropped_unregistered": dropped, "ks_family": ks,
                      "mean_ks_family": mean_ks, "per_etchant_fit_description": per_etchant}
        print(f"{fold}: V1 = {model.c0:.2f} + {model.c1:.4f} S (floor {model.var_floor:.2f}); kappa = {model.k0:.3f} "
              f"+ {model.k1:.5f} S; family {model.family} (KS pg {mean_ks['pg']:.4f}, gamma {mean_ks['gamma']:.4f}); "
              f"line axis {model.line_axis} tau {model.tau_us}; offsets {model.offset_axis}", flush=True)
    return models, pairs, info


def validation_rows(ds: Dataset) -> list[dict]:
    """The 24 inner cross-fit rows: (fold, training field, inner model trained on the other training specimen)."""
    rows = []
    for spec_name in SPECIMENS:
        fold = f"outer_{spec_name}"
        spec = resolve_fold(ds, fold)
        by_roi = {r["roi"]: r for r in spec.train_regions}
        for roi in spec.train_rois:
            own = by_roi[roi]["specimen"]
            other = (spec.train_specimens - {own}).pop()
            rows.append({"fold": fold, "roi": roi, "specimen": own, "etchant": etchant(roi),
                         "inner_model": f"inner_{other}", "t_fast_us": t_fast_of(by_roi[roi])})
    # cross-check with E3's calibration rows
    with open(ROOT / "results" / "e3" / "calibration.csv", newline="", encoding="utf-8") as f:
        e3 = {(r["fold"], r["roi"]): r["inner_model"] for r in csv.DictReader(f) if r["state"] == FAST}
    for r in rows:
        if e3.get((r["fold"], r["roi"])) != r["inner_model"]:
            raise SystemExit(f"{r['fold']} {r['roi']}: inner model {r['inner_model']} != E3 {e3.get((r['fold'], r['roi']))}")
    if len(rows) != 24:
        raise SystemExit(f"expected 24 rows, got {len(rows)}")
    return rows


def stage_validate(out: Path) -> int:
    t0 = time.time()
    ds = Dataset(DATA)
    models, pairs, info = fit_models(ds)
    rows = validation_rows(ds)

    # simulated images at each row's own dwell, 3 realizations (kept in memory: 72 x 1 MB)
    sims, noise_rows, bin_rows = {}, [], []
    for r in rows:
        slow, fast = ds.image(r["roi"], SLOW), ds.image(r["roi"], FAST)
        model, t = models[r["fold"]], r["t_fast_us"]
        for k in REALIZATIONS:
            x = sim.simulate(slow, t, model, sim.rng_for(r["fold"], r["roi"], t, k, "validate"))
            sims[(r["fold"], r["roi"], k)] = x
            c = sim.compare(slow, fast, x, t, pairs[r["roi"]][3])
            noise_rows.append({"fold": r["fold"], "roi": r["roi"], "etchant": r["etchant"], "t_fast_us": t,
                               "realization": k, "family": model.family,
                               **{kk: v for kk, v in c.items() if not kk.startswith("bins")}})
            if k == 0:
                real_bins = {round(b["S"] // sim.BIN_WIDTH): b for b in c["bins_real"]}
                for b in c["bins_sim"]:
                    rb = real_bins.get(round(b["S"] // sim.BIN_WIDTH))
                    if rb is not None:
                        bin_rows.append({"fold": r["fold"], "roi": r["roi"], "etchant": r["etchant"], "S": rb["S"],
                                         "n": rb["n"], "var_real": rb["var"], "var_sim": b["var"],
                                         "skew_real": rb["skew"], "skew_sim": b["skew"]})
    print(f"noise statistics done ({time.time() - t0:.0f} s)", flush=True)

    # segmenter: inner model seeds on the real fast scan and on the simulated images
    by_model = {}
    for r in rows:
        by_model.setdefault(r["inner_model"], []).append(r)
    real, simf, checks = {}, {}, 0
    for inner in sorted(by_model):
        for seed in SEEDS:
            seg = Segmenter(inner, seed)
            for r in by_model[inner]:
                f = seg.fraction(ds.image(r["roi"], FAST), r["roi"])
                want = cached_fraction(inner, seed, r["roi"], FAST)
                if f != want:
                    raise SystemExit(f"pipeline check: {inner} seed {seed} {r['roi']}: {f} != cached {want}")
                checks += 1
                real[(r["fold"], r["roi"], seed)] = f
                for k in REALIZATIONS:
                    simf[(r["fold"], r["roi"], seed, k)] = seg.fraction(sims[(r["fold"], r["roi"], k)], r["roi"])
            seg.close()
            print(f"{inner} seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    print(f"pipeline check: {checks} real fast fractions reproduce the cache exactly", flush=True)

    out_rows = []
    for r in rows:
        key = (r["fold"], r["roi"])
        fr = [real[(*key, s)] for s in SEEDS]
        fs = [[simf[(*key, s, k)] for k in REALIZATIONS] for s in SEEDS]
        sim_mean = [float(np.mean(v)) for v in fs]
        d = float(np.mean([abs(sim_mean[i] - fr[i]) for i in range(len(SEEDS))])) * 100
        signed = float(np.mean([sim_mean[i] - fr[i] for i in range(len(SEEDS))])) * 100
        sim_range = float(np.mean([(max(fs[i][k] for i in range(3)) - min(fs[i][k] for i in range(3)))
                                   for k in range(len(REALIZATIONS))])) * 100
        vr = float(np.mean([n["var_ratio"] for n in noise_rows if (n["fold"], n["roi"]) == key]))
        out_rows.append({**r, **{f"real_seed{s}": fr[i] for i, s in enumerate(SEEDS)},
                         **{f"sim_seed{s}_r{k}": fs[i][k] for i, s in enumerate(SEEDS) for k in REALIZATIONS},
                         "real_range_pp": (max(fr) - min(fr)) * 100, "sim_range_pp_mean": sim_range,
                         "d_pp": d, "signed_diff_pp": signed, "var_ratio_mean": vr})
    d_all = [r["d_pp"] for r in out_rows]
    T = float(np.median([r["real_range_pp"] for r in out_rows]))
    med_vr = float(np.median([r["var_ratio_mean"] for r in out_rows]))
    crit1 = float(np.median(d_all)) <= T
    crit2 = VAR_RATIO_RANGE[0] <= med_vr <= VAR_RATIO_RANGE[1]
    groups = {}
    for et in ETCHANTS:
        g = [r for r in out_rows if r["etchant"] == et]
        groups[et] = {"n": len(g), "median_d_pp": float(np.median([r["d_pp"] for r in g])),
                      "median_real_range_pp": float(np.median([r["real_range_pp"] for r in g])),
                      "median_var_ratio": float(np.median([r["var_ratio_mean"] for r in g])),
                      "mean_signed_diff_pp": float(np.mean([r["signed_diff_pp"] for r in g])),
                      "pass": bool(float(np.median([r["d_pp"] for r in g])) <= T)}
    from scipy.stats import spearmanr

    rho = spearmanr([r["real_range_pp"] for r in out_rows], [r["sim_range_pp_mean"] for r in out_rows])
    result = {
        "written": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "T_median_real_range_pp": T, "median_d_pp": float(np.median(d_all)), "max_d_pp": float(np.max(d_all)),
        "mean_signed_diff_pp": float(np.mean([r["signed_diff_pp"] for r in out_rows])),
        "median_var_ratio": med_vr, "criterion1_pass": bool(crit1), "criterion2_pass": bool(crit2),
        "pass": bool(crit1 and crit2), "groups": groups,
        "groups_with_curve": [et for et in ETCHANTS if crit1 and crit2 and groups[et]["pass"]],
        "spearman_real_vs_sim_range": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
        "pipeline_checks": checks,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "validation_rows.csv", out_rows)
    write_csv(out / "validation_noise.csv", noise_rows)
    write_csv(out / "validation_bins.csv", bin_rows)
    nm = {fold: {**m.to_dict(), **info[fold]} for fold, m in models.items()}
    nm["pairs"] = {roi: {k: v for k, v in vars(p[0]).items() if k != "bins"} | {"bins": p[0].bins}
                   for roi, p in pairs.items()}
    (out / "noise_models.json").write_text(json.dumps(nm, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "validation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    print(f"validate stage done in {time.time() - t0:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------- stage 2: the 12 held-out fields


def load_models(out: Path) -> dict:
    nm = json.loads((out / "noise_models.json").read_text(encoding="utf-8"))
    keys = set(sim.NoiseModel.__dataclass_fields__)
    return {f"outer_{s}": sim.NoiseModel(**{k: v for k, v in nm[f"outer_{s}"].items() if k in keys})
            for s in SPECIMENS}


def score(fr: list[float], ref: float) -> dict:
    est = float(np.mean(fr))
    rng = (max(fr) - min(fr)) * 100
    err = (est - ref) * 100
    acc = rng <= TAU_PP
    return {"estimate": est, "range_pp": rng, "signed_error_pp": err, "error_pp": abs(err),
            "accept_fast": acc, "wrong_accept": bool(acc and abs(err) > TOLERANCE_PP),
            "outside_tol": bool(abs(err) > TOLERANCE_PP),
            **{f"error_seed{s}_pp": abs(f - ref) * 100 for s, f in zip(SEEDS, fr)}}


RUN_FIELDS = ("kind", "fold", "specimen", "roi", "etchant", "dwell_us", "realization", "family",
              "fraction_seed0", "fraction_seed1", "fraction_seed2", "estimate", "range_pp", "reference_fraction",
              "signed_error_pp", "error_pp", "error_seed0_pp", "error_seed1_pp", "error_seed2_pp",
              "accept_fast", "wrong_accept", "outside_tol")


def stage_main(out: Path) -> int:
    t0 = time.time()
    val = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    if not val["pass"]:
        raise SystemExit("validation failed: no held-out field is simulated")
    groups = set(val["groups_with_curve"])
    models = load_models(out)
    ds = Dataset(DATA)
    rows = []
    for spec_name in SPECIMENS:
        fold = f"outer_{spec_name}"
        spec = resolve_fold(ds, fold)
        model = models[fold]
        fields = [r for r in spec.predict_regions if etchant(r["roi"]) in groups]
        imgs = {}
        for reg in fields:
            roi = reg["roi"]
            slow = ds.image(roi, SLOW)
            for t in DWELLS:
                for k in REALIZATIONS:
                    imgs[(roi, t, k)] = sim.simulate(slow, t, model, sim.rng_for(fold, roi, t, k, "main"))
        fr = {}
        for seed in SEEDS:
            seg = Segmenter(fold, seed)
            for reg in fields:
                roi = reg["roi"]
                for view in (FAST, SLOW):
                    f = seg.fraction(ds.image(roi, view), roi)
                    want = cached_fraction(fold, seed, roi, view)
                    if f != want:
                        raise SystemExit(f"pipeline check: {fold} seed {seed} {roi} {view}: {f} != cached {want}")
                    fr[(roi, view, None, seed)] = f
                for t in DWELLS:
                    for k in REALIZATIONS:
                        fr[(roi, t, k, seed)] = seg.fraction(imgs[(roi, t, k)], roi)
            seg.close()
            print(f"{fold} seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
        del imgs
        for reg in fields:
            roi = reg["roi"]
            ref = float(ds.label(roi).mean())  # labels read only here, after validation
            base = {"fold": fold, "specimen": reg["specimen"], "roi": roi, "etchant": etchant(roi),
                    "reference_fraction": ref}
            for kind, view, t in (("real_fast", FAST, t_fast_of(reg)), ("real_slow", SLOW, sim.T_SLOW)):
                f3 = [fr[(roi, view, None, s)] for s in SEEDS]
                rows.append({**base, "kind": kind, "dwell_us": t, "realization": None, "family": None,
                             **{f"fraction_seed{s}": f for s, f in zip(SEEDS, f3)}, **score(f3, ref)})
            for t in DWELLS:
                for k in REALIZATIONS:
                    f3 = [fr[(roi, t, k, s)] for s in SEEDS]
                    rows.append({**base, "kind": "sim", "dwell_us": t, "realization": k, "family": model.family,
                                 **{f"fraction_seed{s}": f for s, f in zip(SEEDS, f3)}, **score(f3, ref)})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", rows, RUN_FIELDS)
    print(f"main stage: {len(rows)} rows written ({time.time() - t0:.0f} s)", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("validate", "main"), required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    return stage_validate(Path(a.out)) if a.stage == "validate" else stage_main(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
