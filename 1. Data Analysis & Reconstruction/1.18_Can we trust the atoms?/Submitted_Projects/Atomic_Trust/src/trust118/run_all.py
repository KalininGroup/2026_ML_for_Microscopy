"""One-command, resumable pipeline.

Stages, in protocol order (each can be run alone with --stage; `all` runs them in sequence):

  prepare    verify downloads and convert them with the starter CLI code
  reproduce  reproduce the starter's published numbers before changing anything
  train      clean bases of dev-train scenes; train SBD, Noise2Void and the heatmap ensemble
  develop    dev-calib only: detections, threshold tuning, main-track selection,
             confidence models, then the freeze record
  evaluate   frozen: ladder evaluation scenes (full coverage, selective, attribution, PR,
             bias/variance, official evaluator)
  transfer   frozen: the ten experimental images, then the Wei images
  report     figures

Re-running a command resumes where it stopped: every image x method x detector is a cache file.

    python -m trust118.run_all --stage all --workers 12
"""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as A
from . import config, contract, freeze, selective, tuning
from .data import manifest

METHODS = list(config.ENHANCERS)
DETECTORS = list(config.FIXED_DETECTORS) + list(config.LEARNED_DETECTORS)
LADDER, EXPERIMENTAL, WEI = "ladder", "experimental", "wei"


def paths():
    p = config.DATA / "prepared"
    return {LADDER: p / "ladder", EXPERIMENTAL: p / "experimental", WEI: p / "wei"}


_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:7.0f} s] {msg}", flush=True)


def _json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


@contextmanager
def soft(step):
    """Run a secondary analysis; on failure, log and record the error and carry on, so that one
    failing analysis never discards hours of computation. Errors go to results/errors.json."""
    try:
        yield
    except Exception as e:  # noqa: BLE001 - deliberately broad, the error is recorded
        import traceback
        log(f"WARNING: {step} failed: {e!r} (recorded in errors.json, run continues)")
        f = config.OUT / "errors.json"
        errs = json.loads(f.read_text()) if f.exists() else []
        errs.append(dict(step=step, error=repr(e), traceback=traceback.format_exc()[-4000:]))
        _json(f, errs)



# ---------------------------------------------------------------- prepare
def stage_prepare():
    from atoms_challenge.download import fetch
    from atoms_challenge.prepare import WEI_AUDITED_SHA256, particlelocseg, wei
    from .data import PLSEG_URL, WEI_URL, download
    raw = config.DATA / "raw"
    P = paths()
    download(PLSEG_URL, config.PLSEG["weights"], "md5", config.PLSEG["md5"])
    if not (P[EXPERIMENTAL] / "manifest.csv").exists():
        particlelocseg(fetch("experimental", raw), P[EXPERIMENTAL], "experimental")
    if not (P[LADDER] / "manifest.csv").exists():
        particlelocseg(fetch("ladder", raw, allow_large=True), P[LADDER], "ladder", None, True)
    if not (P[WEI] / "manifest.csv").exists():
        h5 = download(WEI_URL, raw / "wei_atom.h5", "sha256", WEI_AUDITED_SHA256)
        wei(h5, P[WEI], WEI_AUDITED_SHA256)
    for k, d in P.items():
        if (d / "manifest.csv").exists():
            df = manifest(d)
            log(f"{k}: {len(df)} images, subsplits {df.subsplit.value_counts().to_dict()}")


# ---------------------------------------------------------------- reproduce
def stage_reproduce():
    """Starter detector, sigma 0 (raw) and 1 (Gaussian), on the starter's 30-scene subset and on
    the ten experimental images. Our chain must give the published numbers first."""
    from atoms_challenge.baseline import predict
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.metrics import localization_metrics, pooled
    P = paths()
    published = {"ladder30_test": {"raw": (0.8429, 0.7285), "gaussian": (0.9692, 0.4541)},
                 "ladder30_validation": {"raw": (0.8075, 0.7532), "gaussian": (0.9797, 0.4727)},
                 "experimental": {"raw": (0.9436, 0.4103), "gaussian": (0.9274, 0.2609)}}
    # read the manifests directly: the reproduction always uses the starter's exact subsets
    lad = pd.DataFrame(read_manifest(P[LADDER]))
    lad = lad[lad.group_id.str[-5:].astype(int) < 30]
    sets = {"ladder30_test": (P[LADDER], lad[lad.split == "test"]),
            "ladder30_validation": (P[LADDER], lad[lad.split == "validation"]),
            "experimental": (P[EXPERIMENTAL], pd.DataFrame(read_manifest(P[EXPERIMENTAL])))}
    out = {}
    for name, (d, df) in sets.items():
        res = {}
        for method, sigma in (("raw", 0.0), ("gaussian", 1.0)):
            rows = []
            for r in df.to_dict("records"):
                img, xy = read_sample(d, r)
                rows.append(localization_metrics(predict(img, sigma, 4, 0.25)["xy"], xy, config.TOLERANCE))
            p = pooled(rows)
            pub = published[name][method]
            res[method] = dict(n=len(rows), f1=p["f1"], mean_error_px=p["mean_error_px"],
                               published_f1=pub[0], published_error=pub[1],
                               match=bool(abs(p["f1"] - pub[0]) < 5e-4 and abs(p["mean_error_px"] - pub[1]) < 5e-4))
        out[name] = res
        log(f"reproduce {name}: " + ", ".join(f"{m} F1 {v['f1']:.4f} err {v['mean_error_px']:.4f} "
                                               f"(published {v['published_f1']}/{v['published_error']}, "
                                               f"match {v['match']})" for m, v in res.items()))
    _json(config.OUT / "reproduction.json", out)
    return out


# ---------------------------------------------------------------- train
def stage_train():
    from .data import extract_clean_bases
    from . import nets
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    bases = extract_clean_bases(config.DATA / "raw" / "simulated_SSIM_test_set.pkl", paths()[LADDER],
                                config.CACHE / "train" / "dev_train_bases.npz")
    ts = nets.TrainingSet(paths()[LADDER], bases)
    log(f"training set: {len(ts)} noisy images from {len(set(ts.groups))} dev-train scenes")
    jobs = [("sbd", 0), ("n2v", 0)] + [("heat", s) for s in range(config.NET["n_ensemble"])]
    for kind, seed in jobs:
        nets.train(kind, ts, config.MODELS, seed=seed)
        log(f"network {kind}_{seed} ready")


# ---------------------------------------------------------------- develop
def stage_develop(workers):
    from .pipeline import stage_detect
    from .study import COLUMN_METHODS, image_table
    D = paths()[LADDER]
    log("dev-calib detections")
    stage_detect(LADDER, D, METHODS, DETECTORS, workers, subsplit="dev-calib")
    params = tuning.tune(LADDER, D)
    log(f"tuned thresholds (dev-calib raw): {params}")
    tables = [image_table(LADDER, D, METHODS, det, "dev-calib", workers=workers)
              for det in config.FIXED_DETECTORS]
    choice = A.select_main(tables)
    log(f"main track chosen on dev-calib: {choice['method']} + {choice['detector']} "
        f"(F1 {choice['dev_calib_f1']:.4f})")
    col_methods = tuple(dict.fromkeys(list(COLUMN_METHODS) + [choice["method"]]))
    fit_log = {}
    for det in DETECTORS:
        models = A.fit_confidence(LADDER, D, det, METHODS, col_methods, workers=workers)
        ic = models["image"]
        fit_log[det] = dict(mode=ic.mode, n_fail=ic.n_fail, coef=ic.coef.round(3).to_dict())
        log(f"confidence {det}: image model '{ic.mode}' ({ic.n_fail} dev-calib failures)")
    # acceptance threshold certified on dev-calib for the main track (Learn-then-Test)
    m = A.load_confidence(choice["detector"])
    oof = m["image"].oof
    oof = oof[oof.method == choice["method"]]
    ltt = selective.certify(oof.conf.values, oof.fail.values, oof.group_id.values)
    choice["acceptance_threshold"] = ltt["threshold"]
    choice["acceptance_alpha"] = ltt["alpha"]
    choice["col_methods"] = list(col_methods)
    ltt["table"].to_csv(config.OUT / "ltt_dev_calib.csv", index=False)
    head = f"Learn-then-Test on dev-calib (out-of-fold, {ltt['n_groups']} scenes, targets {ltt['alphas']}): "
    if ltt["threshold"] is None:
        log(head + "no threshold certified")
    else:
        log(head + f"threshold {ltt['threshold']} certifies a failure rate <= {ltt['alpha']} among accepted "
            f"images with probability >= {1 - ltt['delta']:.2f}")
    rec = freeze.write(choice)
    _json(config.OUT / "development_log.json", dict(choice=choice, tuned=tuning.current(), confidence=fit_log))
    log(f"FROZEN at {rec['frozen_at_utc']} fingerprint {rec['fingerprint']}")


# ---------------------------------------------------------------- shared evaluation
def _evaluate_dataset(name, D, subsplit, split, choice, workers, out):
    """Detections, frozen confidence, full-coverage summaries and official evaluator runs."""
    from .pipeline import stage_detect
    stage_detect(name, D, METHODS, DETECTORS, workers, subsplit=subsplit)
    imgs, cols = {}, {}
    for det in DETECTORS:
        imgs[det], cols[det] = A.apply_confidence(name, D, det, METHODS, A.load_confidence(det),
                                                  subsplit, workers=workers)
    img_all = pd.concat(imgs.values(), ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    img_all.to_csv(out / "per_image.csv", index=False)
    A.summary(img_all).to_csv(out / "full_coverage.csv", index=False)
    # official evaluator: main track, the raw baseline with the same detector, learned track
    tracks = [(choice["method"], choice["detector"]), ("raw", choice["detector"]),
              ("raw", "heat"), ("raw", "plseg")]
    official = {}
    for method, det in tracks:
        rows = A.contract_rows(name, D, method, det, imgs[det], cols[det], subsplit)
        pred = contract.write_predictions(out / "predictions" / f"{method}+{det}.csv", rows)
        s = contract.official_evaluate(D, pred, out / "official" / f"{method}+{det}", split=split)
        official[f"{method}+{det}"] = s["methods"]["participant"]
        a = s["methods"]["participant"]["all_images"]
        log(f"{name} official {method}+{det}: F1 {a['f1']:.4f}, error {a['mean_error_px']:.3f} px")
    _json(out / "official_summary.json", official)
    sel = A.selective_report(img_all, ["conf", "conf_model", "score_median", "agree_raw",
                                       "stab_renoise"], by=("method", "detector"), subsplit=subsplit)
    sel.to_csv(out / "selective_scores.csv", index=False)
    return imgs, cols, img_all


def stage_evaluate(workers):
    rec = freeze.check()
    choice = rec["choice"]
    D, out = paths()[LADDER], config.OUT / LADDER
    imgs, cols, img_all = _evaluate_dataset(LADDER, D, "eval", "test", choice, workers, out)
    A.summary(img_all, by=("method", "detector", "level"), n=300).to_csv(out / "per_level.csv", index=False)
    # acceptance rule frozen on dev-calib, applied to evaluation scenes
    main = imgs[choice["detector"]]
    main = main[main.method == choice["method"]]
    thr = choice["acceptance_threshold"]
    acc = main.conf >= thr if thr is not None else np.zeros(len(main), bool)
    _json(out / "acceptance_rule.json", dict(
        threshold=thr, coverage=float(acc.mean()),
        accepted_failure_rate=float((main.f1[acc] < config.FAIL_F1).mean()) if acc.any() else None,
        reliable_yield=float(((main.f1 >= config.FAIL_F1) & acc).mean()),
        target=choice.get("acceptance_alpha"), targets=list(config.RISK_TARGETS), delta=config.RISK_DELTA))
    with soft("calibration"):
        # calibration of the image probability on evaluation scenes, per detector and for the main track
        from .confidence import brier, calibration_table
        calib = []
        for det, d in imgs.items():
            for scope, sub in (("pooled", d), ("main-method", d[d.method == choice["method"]])):
                y = (sub.f1 >= config.FAIL_F1).astype(float).values
                t, ece = calibration_table(sub.conf_model.values, y)
                calib.append(dict(detector=det, scope=scope, ece=ece, brier=brier(sub.conf_model, y),
                                  n=len(sub), failures=int((1 - y).sum())))
                t.assign(detector=det, scope=scope).to_csv(out / f"reliability_{det}_{scope}.csv", index=False)
        pd.DataFrame(calib).to_csv(out / "calibration.csv", index=False)
    with soft("column calibration"):
        # column confidence on evaluation scenes
        from .confidence import calibration_table as ct
        crow = []
        for det, c in cols.items():
            lab = c.dropna(subset=["is_true"])
            _, ece = ct(lab.p_true.values, lab.is_true.values)
            tp = lab[lab.is_true == 1]
            crow.append(dict(detector=det, ece=ece, bound_coverage=float(np.mean(tp.err <= tp.err_bound)),
                             target=config.COLUMN_COVERAGE, n_columns=len(lab)))
        pd.DataFrame(crow).to_csv(out / "column_calibration.csv", index=False)
    # error attribution, threshold-free comparison, bias/variance
    from .study import attribution_table, bias_variance, pr_table
    from .evaluate import average_precision
    with soft("attribution"):
        for det in config.FIXED_DETECTORS:
            attribution_table(LADDER, D, METHODS, det, "eval", workers).to_csv(out / f"attribution_{det}.csv", index=False)
    with soft("precision-recall"):
        pr = pr_table(LADDER, D, METHODS, "eval")
        pr.to_csv(out / "pr_v2.csv", index=False)
        pd.DataFrame([dict(method=m, ap=average_precision(g), best_f1=g.f1.max()) for m, g in pr.groupby("method")]
                     ).to_csv(out / "ap_v2.csv", index=False)
    with soft("bias and variance"):
        size = dict(n_scenes=2, reps=4) if config.MAX_SCENES else {}  # smoke mode: plumbing only
        bv, ck = bias_variance(LADDER, D, ["raw", "gauss", "bm3d", "unet_n2v", "unet_sbd"], workers=workers, **size)
        bv.to_csv(out / "bias_variance.csv", index=False)
        ck.to_csv(out / "bias_variance_fidelity.csv", index=False)
    with soft("measure on raw"):
        measure_on_raw(img_all, out)
    log("ladder evaluation written to " + str(out))


def measure_on_raw(img_all, out):
    """'Enhance for the eye, measure on raw': learned detectors on raw versus every fixed or
    learned detector after enhancement."""
    s = A.summary(img_all, boot=False)
    s["track"] = np.where(s.detector.isin(config.LEARNED_DETECTORS), "learned detector", "fixed detector")
    s.sort_values("f1", ascending=False).to_csv(out / "measure_on_raw.csv", index=False)


# ---------------------------------------------------------------- transfer
def _tolerance_sweep(name, D, tracks, out):
    from atoms_challenge.metrics import localization_metrics, pooled
    from .pipeline import load_det
    from .store import Store
    from .data import read_image
    st = Store(name)
    df = manifest(D, "eval")
    rows = []
    for method, det in tracks:
        for tol in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            res = [localization_metrics(load_det(st, det, method, "main", r.image_id)["xy"],
                                        read_image(D, r)[1], tol) for r in df.itertuples()]
            rows.append(dict(method=method, detector=det, tolerance_px=tol, f1=pooled(res)["f1"]))
    pd.DataFrame(rows).to_csv(out / "tolerance_sweep.csv", index=False)


def _annotation_floor(D, out):
    """Distance between each reference and a Gaussian fitted on the raw image at that reference:
    an order of magnitude of the reference error itself."""
    from .crlb import fit_column
    from .data import read_image
    from .enhance import normalize
    rows = []
    for r in manifest(D, "eval").itertuples():
        img, ref = read_image(D, r)
        x = normalize(img)
        d = [float(np.hypot(*(fit_column(x, cx, cy)[3:5] - np.array([cx, cy])))) for cx, cy in ref]
        rows.append(dict(image_id=r.image_id, n=len(ref), median_ref_to_fit_px=float(np.median(d))))
    df = pd.DataFrame(rows)
    df.to_csv(out / "annotation_floor.csv", index=False)
    return df


def _wei_materials(D):
    """Material and calibration of each Wei image from the source metadata table."""
    import h5py
    from atoms_challenge.restricted_pickle import load_names
    meta = json.loads((Path(D) / "metadata.json").read_text())
    h5 = config.DATA / "raw" / "wei_atom.h5"
    rows = []
    with h5py.File(h5, "r") as f:
        t = f["metadata/table"]
        nums = load_names(t.attrs["values_block_0_kind"])
        strs = load_names(t.attrs["values_block_1_kind"])
        for row in t:
            m = dict(zip(nums, map(float, row["values_block_0"])))
            m.update(zip(strs, [x.decode().rstrip("\x00") for x in row["values_block_1"]]))
            rows.append(m)
    df = pd.DataFrame(rows)
    df["image_id"] = "wei-" + df["key"].astype(str)
    # the source spells the unit with the angstrom sign (U+212B); use a plain ASCII name
    df = df.rename(columns={c: "dose_e_per_A2" for c in df.columns if c.lower().startswith("dose")})
    return df, meta


def stage_transfer(workers):
    rec = freeze.check()
    choice = rec["choice"]
    tracks = [(choice["method"], choice["detector"]), ("raw", choice["detector"]), ("gauss", choice["detector"]),
              ("raw", "heat"), ("raw", "plseg")]
    for name in (EXPERIMENTAL, WEI):
        D = paths()[name]
        if not (D / "manifest.csv").exists():
            log(f"{name}: not prepared, skipped")
            continue
        out = config.OUT / name
        imgs, cols, img_all = _evaluate_dataset(name, D, "eval", "test", choice, workers, out)
        with soft("tolerance sweep"):
            _tolerance_sweep(name, D, tracks, out)
        if name == EXPERIMENTAL:
            with soft("annotation floor"):
                fl = _annotation_floor(D, out)
                log(f"experimental annotation floor: median {fl.median_ref_to_fit_px.median():.3f} px")
        if name == WEI:
            with soft("wei per material"):
                mat, _ = _wei_materials(D)
                mat["material"] = mat["Material_orientation"].str.split("[").str[0]
                per = img_all.merge(mat[["image_id", "material", "Material_orientation", "dose_e_per_A2"]],
                                    on="image_id", how="left")
                man = manifest(D)[["image_id", "pixel_size_nm"]]
                per = per.merge(man, on="image_id", how="left")
                # errors in nm image by image (calibrations differ: never pool pixels across images)
                per["mean_error_nm"] = per.mean_error_px * pd.to_numeric(per.pixel_size_nm, errors="coerce")
                per.to_csv(out / "per_image_with_material.csv", index=False)
                pm = A.summary(per, by=("method", "detector", "material"), boot=False)
                nm = per.groupby(["method", "detector", "material"]).mean_error_nm.median().rename("median_image_error_nm")
                pm.merge(nm.reset_index(), on=["method", "detector", "material"]).to_csv(out / "per_material.csv", index=False)
                # secondary criterion of the original benchmark: 0.5 angstrom tolerance, per image
            with soft("wei half angstrom"):
                _wei_half_angstrom(D, tracks, out)
        log(f"{name}: transfer written to {out}")


def _wei_half_angstrom(D, tracks, out):
    from atoms_challenge.metrics import localization_metrics, pooled
    from .pipeline import load_det
    from .store import Store
    from .data import read_image
    st = Store(WEI)
    rows = []
    for method, det in tracks:
        res = []
        for r in manifest(D, "eval").itertuples():
            if not r.pixel_size_nm:
                continue
            tol = 0.05 / float(r.pixel_size_nm)  # 0.5 angstrom in pixels
            res.append(localization_metrics(load_det(st, det, method, "main", r.image_id)["xy"],
                                            read_image(D, r)[1], tol))
        p = pooled(res)
        rows.append(dict(method=method, detector=det, n_images=len(res), f1_half_angstrom=p["f1"]))
    pd.DataFrame(rows).to_csv(out / "half_angstrom.csv", index=False)


# ---------------------------------------------------------------- report
def stage_report():
    from . import figures
    freeze.check()
    with soft("figures"):
        figures.make_all(config.OUT)
    log("figures written to " + str(config.OUT / "figures"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", default="all",
                   choices=["all", "prepare", "reproduce", "train", "develop", "evaluate", "transfer", "report"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-scenes", type=int, default=None,
                   help="smoke mode: first N scenes of every subsplit (separate cache/results)")
    p.add_argument("--net-steps", type=int, default=None, help="override network training steps")
    a = p.parse_args(argv)
    import importlib
    import os
    if a.max_scenes:
        os.environ["TRUST118_MAX_SCENES"] = str(a.max_scenes)
    if a.net_steps:
        os.environ["TRUST118_NET_STEPS"] = str(a.net_steps)
    importlib.reload(config)  # worker processes read the same environment variables
    log(f"cache {config.CACHE} | results {config.OUT} | device {config.device()}")
    stages = ["prepare", "reproduce", "train", "develop", "evaluate", "transfer", "report"] \
        if a.stage == "all" else [a.stage]
    for s in stages:
        log(f"=== stage {s} ===")
        if s == "prepare":
            stage_prepare()
        elif s == "reproduce":
            stage_reproduce()
        elif s == "train":
            stage_train()
        elif s == "develop":
            if not freeze.record_path().exists():
                stage_develop(a.workers)
            else:
                log("already frozen; development skipped (delete results/freeze.json to redo)")
        elif s == "evaluate":
            stage_evaluate(a.workers)
        elif s == "transfer":
            stage_transfer(a.workers)
        elif s == "report":
            stage_report()


if __name__ == "__main__":
    main()
