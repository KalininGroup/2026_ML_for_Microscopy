"""E15 (post hoc): predict with the 9 E15 outer models; no training, no tuning, no map written.

    .venv/Scripts/python.exe -I -u scripts/e15_evaluate.py                    # E15 models (runs_e15)
    .venv/Scripts/python.exe -I -u scripts/e15_evaluate.py --check-starter    # same code on the starter-only
                                                     # models (runs/), compared with the saved starter results

Choices fixed before the run: logs/e15_choices_before_run.md. Inference is that of src/ours/predict.py and
scripts/other_sem_eval.py (imported, not copied): 8 test-time transforms, mean sigmoid map stored as float16,
p > 0.5, z-score over the 1024 crop being predicted. Maps stay in memory; only fractions are written.

Per fold outer_<S> and seed: the model of that fold (trained without any view of S) predicts
(1) the 4 held-out fields of S, all four views (E1 rows), and the fused bse_low+bse_high fraction with
    ours.fuse.fuse_views (bse_low the reference), as results/e3/heldout.csv holds it for E12;
(2) every other-microscope image of S (189 in all over the folds, scripts/other_sem_eval.py's crops), and
    for each fast BSE image the fused fraction with the slow BSE image of the same field and instrument.
Guards before any prediction: the checkpoint's fold and seed, its training regions exclude S, and its
recorded extra images include no view of S and no VEGA3 image.
Writes results/e15_e1/roi_results.csv, results/e15_e12/heldout.csv, results/e15_other_sem/roi_results.csv and
results/e15_other_sem/fused_pairs.csv (or, with --check-starter, results/e15_extra_images/starter_check.md).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
from ours import fuse  # noqa: E402
from ours.common import VIEWS, normalise_whole, resolve_fold, run_dir, sha256_file  # noqa: E402
from ours.predict import load_model, tta_member_probs  # noqa: E402
from reliable_sem.core import Dataset, iou  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ose = _load_script("other_sem_eval")  # prepare_image, read_palette, verify_downloads, wait_for_gpu

SPECIMENS = ex.SPECIMENS
SEEDS = (0, 1, 2)
THRESHOLD = 0.5
FAST, SLOW = "bse_low", "bse_high"
FUSED = f"{FAST}+{SLOW}"
OUT_E1 = ROOT / "results/e15_e1"
OUT_E12 = ROOT / "results/e15_e12"
OUT_OTHER = ROOT / "results/e15_other_sem"
OUT_MAIN = ROOT / "results/e15_extra_images"


def predict16(model_fn, image_uint8, dev, tta_batch) -> tuple[np.ndarray, list[float]]:
    """float16 mean sigmoid map over the 8 transforms (exactly what predict.py caches) and the members'
    fractions."""
    import torch

    x = torch.from_numpy(normalise_whole(image_uint8))[None, None].to(dev)
    members = tta_member_probs(model_fn, x, tta_batch)[:, 0]
    member_frac = [float((m > THRESHOLD).float().mean()) for m in members]
    fused16 = members.mean(0).cpu().numpy().astype(np.float16)
    del x, members
    return fused16, member_frac


def check_model(ck: dict, fold: str, seed: int, specimen: str, spec, specimen_of: dict, e15: bool) -> None:
    if ck["fold"] != fold or ck["seed"] != seed:
        raise SystemExit(f"checkpoint is fold {ck['fold']} seed {ck['seed']}, expected {fold} seed {seed}")
    trained = set(ck["config"]["training_rois"])
    if trained & set(spec.predict_rois) or {specimen_of[r] for r in trained} != set(SPECIMENS) - {specimen}:
        raise SystemExit(f"{fold} seed {seed}: trained on {sorted(trained)}; refusing to predict {specimen}")
    if e15:
        ex.check_checkpoint_extras(ck, specimen)  # raises LeakageError on any view of S or a VEGA3 image


def run(args) -> dict:
    import torch

    runs_root = ROOT / args.runs
    dataset = Dataset(ROOT / "data/processed")
    specimen_of = {r["roi"]: r["specimen"] for r in dataset.regions}
    manifest = pd.read_csv(ROOT / "results/other_sem/manifest.csv")
    downloads = pd.read_csv(ROOT / "results/other_sem/downloads.csv")
    mc = pd.read_csv(ROOT / "results/other_sem/mask_check.csv")
    palette = ose.read_palette(ROOT / "data/raw/Classes.txt")
    ose.verify_downloads(downloads)
    meta = manifest.set_index("file_id")
    mcx = mc.set_index("file_id")
    nl_crop = {r["roi"]: r["crop_yxhw"] for r in dataset.regions}
    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    dev = torch.device(args.device if use_cuda else "cpu")

    e1_rows, heldout_rows, other_rows, pair_rows, provenance = [], [], [], [], {}
    folds = [f"outer_{s}" for s in SPECIMENS]
    seeds = SEEDS
    if args.check_starter:
        folds, seeds = [args.check_fold], (args.check_seed,)
    for fold in folds:
        specimen = fold.split("_", 1)[1]
        spec = resolve_fold(dataset, fold)
        fids = [int(f) for f in mc.file_id if meta.loc[f, "specimen"] == specimen]
        prepared = {}
        for fid in fids:
            img_c, lab_c, crop, frame_hw = ose.prepare_image(fid, mcx.loc[fid], palette)
            if not mcx.loc[fid, "resized"] and crop != nl_crop[meta.loc[fid, "roi"]]:
                raise SystemExit(f"{fid}: crop {crop} != NanoLab crop")
            prepared[fid] = (img_c, lab_c, crop, frame_hw)
        slow_of = {(meta.loc[f, "sem"], meta.loc[f, "roi"]): f for f in fids
                   if meta.loc[f, "detector"] == "BSE" and meta.loc[f, "dwell_cat"] == "high"}
        for seed in seeds:
            final = run_dir(runs_root, fold, seed) / "final.pt"
            if use_cuda:
                ose.wait_for_gpu(args.min_gpu_free_gb)
            model, ck = load_model(final, dev)
            check_model(ck, fold, seed, specimen, spec, specimen_of, e15=not args.check_starter)
            sha = sha256_file(final)
            provenance[f"{fold}/seed{seed}"] = {"checkpoint": final.relative_to(ROOT).as_posix(), "sha256": sha,
                                                "extra_images": len(ck["settings"].get("e15_extra_file_ids", []))}

            def model_fn(inp):
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                    return model(inp)

            t0 = time.perf_counter()
            with torch.inference_mode():
                # (1) the held-out fields, four views each
                for region in spec.predict_regions:
                    roi = region["roi"]
                    truth = dataset.label(roi)
                    if list(truth.shape) != list(region["crop_yxhw"][-2:]):
                        raise SystemExit(f"{roi}: label shape {truth.shape}")
                    reference = float(truth.mean())
                    maps = {}
                    for view in VIEWS:
                        image = dataset.image(roi, view)
                        if list(image.shape) != list(region["crop_yxhw"][-2:]):
                            raise SystemExit(f"{roi} {view}: image shape {image.shape}")
                        m16, _ = predict16(model_fn, image, dev, args.tta_batch)
                        mask = m16.astype(np.float32) > THRESHOLD
                        pred = float(mask.mean())
                        e1_rows.append({
                            "seed": seed, "fold": fold, "specimen": specimen, "roi": roi, "view": view,
                            "policy": f"unet_{view}", "threshold": THRESHOLD, "predicted_fraction": pred,
                            "reference_fraction": reference, "error_pp": abs(pred - reference) * 100,
                            "signed_error_pp": (pred - reference) * 100, "iou": iou(mask, truth),
                            "cost_single_view": float(float(region["views"][view]["dwell_s"]) * 1e6
                                                      * np.prod(region["crop_yxhw"][-2:])),
                            "checkpoint_sha256": sha})
                        if view in (FAST, SLOW):
                            maps[view] = m16
                    f = fuse.fuse_views({FAST: maps[FAST], SLOW: maps[SLOW]}, fuse.REFERENCE, fuse.THRESHOLD)
                    for state, est, mode in ((FAST, float(np.mean(maps[FAST].astype(np.float32) > THRESHOLD)), "single"),
                                             (FUSED, f.fraction, f.mode)):
                        heldout_rows.append({
                            "seed": seed, "fold": fold, "held_out_specimen": specimen, "state": state, "roi": roi,
                            "estimate": est, "mode": mode, "reference_fraction": reference,
                            "error_pp": abs(est - reference) * 100, "signed_error_pp": (est - reference) * 100})
                    del maps, f
                # (2) the other-microscope images of S
                bse_maps = {}
                for fid in fids:
                    r = meta.loc[fid]
                    if r.specimen != specimen:
                        raise SystemExit("fold rule violated")
                    img_c, lab_c, crop, frame_hw = prepared[fid]
                    m16, member_frac = predict16(model_fn, img_c, dev, args.tta_batch)
                    p = m16.astype(np.float32)
                    mask = p > THRESHOLD
                    pred, ref = float(mask.mean()), float(lab_c.mean())
                    other_rows.append({
                        "seed": seed, "fold": fold, "specimen": specimen, "roi": r.roi, "sem": r["sem"],
                        "detector": r.detector, "voltage": int(r.voltage), "dwell_s": float(r.dwell_s),
                        "dwell_cat": r.dwell_cat, "resized": bool(mcx.loc[fid, "resized"]),
                        "frame_h": frame_hw[0], "frame_w": frame_hw[1], "crop_top": crop[0], "crop_left": crop[1],
                        "crop_h": crop[2], "crop_w": crop[3], "predicted_fraction": pred, "reference_fraction": ref,
                        "error_pp": abs(pred - ref) * 100, "signed_error_pp": (pred - ref) * 100,
                        "tta_spread_pp": float(np.std(member_frac)) * 100, "iou": iou(mask, lab_c),
                        "file_id": fid, "trained_on_this_instrument": r["sem"] in ex.EXTRA_SEMS and not args.check_starter,
                        "checkpoint_sha256": sha})
                    if r.detector == "BSE":
                        bse_maps[fid] = m16
                for fid in fids:
                    r = meta.loc[fid]
                    if not (r.detector == "BSE" and r.dwell_cat == "low"):
                        continue
                    sfid = slow_of.get((r["sem"], r.roi))
                    if sfid is None:
                        continue
                    if prepared[fid][2] != prepared[sfid][2] or prepared[fid][3] != prepared[sfid][3]:
                        raise SystemExit(f"files {fid} and {sfid}: frame or crop differ")
                    f = fuse.fuse_views({FAST: bse_maps[fid], SLOW: bse_maps[sfid]}, fuse.REFERENCE, fuse.THRESHOLD)
                    pair_rows.append({"seed": seed, "fold": fold, "specimen": specimen, "roi": r.roi, "sem": r["sem"],
                                      "fast_file_id": fid, "slow_file_id": int(sfid),
                                      "fast_fraction": float(np.mean(bse_maps[fid].astype(np.float32) > THRESHOLD)),
                                      "slow_fraction": float(np.mean(bse_maps[sfid].astype(np.float32) > THRESHOLD)),
                                      "fused_fraction": f.fraction, "mode": f.mode})
                del bse_maps
            print(f"{fold} seed {seed}: 16 held-out maps, {len(fids)} other-microscope images in "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)
            del model, ck
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
        del prepared
        gc.collect()
    return {"e1": pd.DataFrame(e1_rows), "heldout": pd.DataFrame(heldout_rows), "other": pd.DataFrame(other_rows),
            "pairs": pd.DataFrame(pair_rows), "provenance": provenance}


def check_starter(res: dict, fold: str, seed: int) -> list[str]:
    """The same code on a starter-only model must give the saved starter fractions."""
    out = [f"# E15 evaluation code on a starter-only model ({fold}, seed {seed})", "",
           "Run before any E15 model was evaluated. Compares this script's fractions with the saved results of the "
           "starter-only models (`results/e1_seeds012`, `results/e3/heldout.csv`, `results/other_sem/roi_results.csv`, "
           "`results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv`).", ""]
    e1 = pd.read_csv(ROOT / "results/e1_seeds012/roi_results.csv")
    a = res["e1"].merge(e1[(e1.seed == seed) & (e1.fold == fold)], on=["roi", "view"], suffixes=("", "_saved"))
    d_e1 = (a.predicted_fraction - a.predicted_fraction_saved).abs()
    h = pd.read_csv(ROOT / "results/e3/heldout.csv")
    h = h[(h.seed == seed) & h.state.isin([FAST, FUSED])]
    b = res["heldout"].merge(h, on=["roi", "state"], suffixes=("", "_saved"))
    d_h = (b.estimate - b.estimate_saved).abs()
    modes_same = bool((b["mode"] == b["mode_saved"]).all())
    o = pd.read_csv(ROOT / "results/other_sem/roi_results.csv")
    c = res["other"].merge(o[o.seed == seed], on="file_id", suffixes=("", "_saved"))
    d_o = (c.predicted_fraction - c.predicted_fraction_saved).abs()
    e12 = pd.read_csv(ROOT / "results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv")
    e12 = e12[e12.tau_pp == e12.tau_pp.min()].copy()
    e12["fast_file_id"] = e12["item"].astype(str).str.split("+").str[0].astype(int)
    p = res["pairs"].merge(e12, on="fast_file_id")
    d_p = (p.fused_fraction - p[f"fused_fraction_seed{seed}"]).abs()
    out += ["| Quantity | Rows compared | Exactly equal | Largest difference (pp) |", "|---|---|---|---|",
            f"| E1 single-view fraction | {len(a)} | {int((d_e1 == 0).sum())} | {100 * d_e1.max():.6f} |",
            f"| bse_low and fused bse_low+bse_high estimate (E3/E12 input) | {len(b)} | {int((d_h == 0).sum())} | "
            f"{100 * d_h.max():.6f} |",
            f"| other-microscope fraction | {len(c)} | {int((d_o == 0).sum())} | {100 * d_o.max():.6f} |",
            f"| other-microscope fused fast+slow BSE fraction | {len(p)} | {int((d_p == 0).sum())} | "
            f"{100 * d_p.max():.6f} |", "",
            f"Fusion modes identical: {modes_same}."]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs_e15")
    ap.add_argument("--check-starter", action="store_true")
    ap.add_argument("--check-fold", default="outer_AsCast")
    ap.add_argument("--check-seed", type=int, default=0)
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    a = ap.parse_args(argv)
    if a.check_starter:
        a.runs = "runs"
    res = run(a)
    if a.check_starter:
        OUT_MAIN.mkdir(parents=True, exist_ok=True)
        lines = check_starter(res, a.check_fold, a.check_seed)
        (OUT_MAIN / "starter_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 0
    for d in (OUT_E1, OUT_E12, OUT_OTHER):
        d.mkdir(parents=True, exist_ok=True)
    if len(res["e1"]) != 12 * 4 * 3 or len(res["heldout"]) != 12 * 2 * 3:
        raise SystemExit("unexpected number of held-out rows")
    if res["other"].file_id.nunique() != 189 or len(res["pairs"]) != 35 * 3:
        raise SystemExit("unexpected number of other-microscope rows")
    res["e1"].to_csv(OUT_E1 / "roi_results.csv", index=False)
    res["heldout"].to_csv(OUT_E12 / "heldout.csv", index=False)
    res["other"].sort_values(["seed", "specimen", "roi", "sem", "detector", "dwell_cat"]).to_csv(
        OUT_OTHER / "roi_results.csv", index=False)
    res["pairs"].to_csv(OUT_OTHER / "fused_pairs.csv", index=False)
    (OUT_E1 / "provenance.json").write_text(json.dumps(res["provenance"], indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_E1 / 'roi_results.csv'}, {OUT_E12 / 'heldout.csv'}, {OUT_OTHER / 'roi_results.csv'}, "
          f"{OUT_OTHER / 'fused_pairs.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
