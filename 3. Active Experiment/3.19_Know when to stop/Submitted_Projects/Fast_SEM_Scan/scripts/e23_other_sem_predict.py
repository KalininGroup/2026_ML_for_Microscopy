"""E23: the fresh outer models (seeds 3, 4, 5) on the 35 fast BSE images of the other microscopes and their slow
partners. Inference only; no map is written to disk.

    .venv/Scripts/python.exe -I -u scripts/e23_other_sem_predict.py --check   # seed 0 of one fold, a few pairs,
                                                                              # against E12's stored fractions
    .venv/Scripts/python.exe -I -u scripts/e23_other_sem_predict.py           # seeds 3, 4, 5, all three folds

Choices fixed before the run: logs/e23_choices_before_run.md. Inference is exactly that of
scripts/other_sem_eval.py (imported, not copied: its image preparation, crop, GPU wait) with src/ours/predict.py's
model loading and 8 test-time transforms: per-image z-score over the 1024 crop, mean sigmoid map over the 8
transforms stored as float16 in memory, p > 0.5, float16 autocast on the GPU. Per seed and pair the fast fraction
(ours.agreement.fast_fraction) and the fused fast+slow fraction of the "always slow BSE (fused)" control
(ours.agreement.fused_fraction, fast image the reference), as E12 computed them from the cached maps.

Guards before any prediction: all nine checkpoints and their 12-field caches exist (so no training or caching
is still running); each checkpoint is the fold and seed asked for, trained only on the other two specimens, with
no extra images, and its run config (settings, regions, data) equals seed 0's of the same fold.
Writes results/e23_fresh_models/other_sem_seeds345.csv (or, with --check, predict_check.md).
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

from ours.agreement import fast_fraction, fused_fraction  # noqa: E402
from ours.common import normalise_whole, run_dir, sha256_file  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ose = _load_script("other_sem_eval")  # prepare_image, read_palette, verify_downloads, wait_for_gpu, SPECIMENS

FRESH_SEEDS = (3, 4, 5)
OUT = ROOT / "results/e23_fresh_models"
OUT_CSV = OUT / "other_sem_seeds345.csv"
CHECK_MD = OUT / "predict_check.md"
E12_ROWS = ROOT / "results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv"
OTHER_ROWS = ROOT / "results/other_sem/roi_results.csv"
CHECK_TOL_PP = 0.02
SAME_CONFIG_KEYS = ("kind", "fold_specimen", "training_specimens", "excluded_specimens", "training_rois",
                    "predict_rois", "train_frames_hw", "ignore_share", "settings", "warmup_steps", "selection",
                    "data", "data_index_sha256", "train_data", "train_data_index_sha256")


# ---------------------------------------------------------------- guards


def nine_models_ready(runs_root: Path = ROOT / "runs", cache_root: Path = ROOT / "cache/probs") -> list[str]:
    """What is still missing among the nine fresh models: final.pt and a finished 12-field cache (meta.json
    written last by ours.predict, with the checkpoint's sha256)."""
    missing = []
    for s in ose.SPECIMENS:
        for k in FRESH_SEEDS:
            final = run_dir(runs_root, f"outer_{s}", k) / "final.pt"
            meta = cache_root / f"outer_{s}" / f"seed{k}" / "meta.json"
            if not final.exists():
                missing.append(str(final.relative_to(ROOT)))
            elif not meta.exists():
                missing.append(str(meta.relative_to(ROOT)))
            elif json.loads(meta.read_text(encoding="utf-8")).get("checkpoint_sha256") != sha256_file(final):
                missing.append(f"{meta.relative_to(ROOT)} (written for another checkpoint)")
    return missing


# evaluate.py makes the E1 to E3 tables; train.py, model.py, augment.py, common.py and predict.py do not import it.
# It was edited after seeds 0-2 were trained (14 Dec) and before seeds 3-5. Found by the check below on 17 Dec, before
# any fraction of seeds 3-5 had been read; every other shared file hashes the same.
NOT_USED_IN_TRAINING = {"evaluate.py"}


def same_config_as_seed0(runs_root: Path, fold: str, seed: int) -> None:
    """Same command, code and settings as seed 0 of the fold: the run configs may differ only in seed, time,
    git state, versions, runtime and the list of code files hashed (training code files must hash the same)."""
    a = json.loads((run_dir(runs_root, fold, 0) / "config.json").read_text(encoding="utf-8"))
    b = json.loads((run_dir(runs_root, fold, seed) / "config.json").read_text(encoding="utf-8"))
    diff = [k for k in SAME_CONFIG_KEYS if a.get(k) != b.get(k)]
    code = [f for f in set(a.get("code_sha256", {})) & set(b.get("code_sha256", {}))
            if a["code_sha256"][f] != b["code_sha256"][f] and f not in NOT_USED_IN_TRAINING]
    if diff or code or b.get("seed") != seed or b.get("fold") != fold:
        raise SystemExit(f"{fold} seed {seed}: run config differs from seed 0 in {diff + code} "
                         f"(or names fold {b.get('fold')} seed {b.get('seed')})")


def check_checkpoint(ck: dict, fold: str, seed: int, specimen: str, specimen_of: dict) -> None:
    if ck["fold"] != fold or ck["seed"] != seed:
        raise SystemExit(f"checkpoint is fold {ck['fold']} seed {ck['seed']}, expected {fold} seed {seed}")
    trained = {specimen_of[r] for r in ck["config"]["training_rois"]}
    if specimen in trained or trained != set(ose.SPECIMENS) - {specimen}:
        raise SystemExit(f"{fold} seed {seed}: trained on {sorted(trained)}; refusing to predict {specimen}")
    if ck.get("settings", {}).get("e15_extra_file_ids"):
        raise SystemExit(f"{fold} seed {seed}: has extra training images; E23 models are starter-only")


# ---------------------------------------------------------------- pairs and inference


def fast_slow_pairs(manifest: pd.DataFrame, mc: pd.DataFrame, specimen: str) -> list[tuple[int, int]]:
    """(fast BSE file, slow BSE file of the same field on the same instrument), as E12 paired them."""
    meta = manifest.set_index("file_id")
    fids = [int(f) for f in mc.file_id if meta.loc[f, "specimen"] == specimen]
    slow_of = {(meta.loc[f, "sem"], meta.loc[f, "roi"]): f for f in fids
               if meta.loc[f, "detector"] == "BSE" and meta.loc[f, "dwell_cat"] == "high"}
    pairs = []
    for f in sorted(fids):
        if meta.loc[f, "detector"] == "BSE" and meta.loc[f, "dwell_cat"] == "low":
            s = slow_of.get((meta.loc[f, "sem"], meta.loc[f, "roi"]))
            if s is None:
                raise SystemExit(f"fast BSE file {f} has no slow BSE partner")
            pairs.append((f, int(s)))
    return pairs


def predict16(model_fn, image_uint8, dev, tta_batch) -> np.ndarray:
    """float16 mean sigmoid map over the 8 transforms, as other_sem_eval.py caches it."""
    import torch

    from ours.predict import tta_member_probs

    x = torch.from_numpy(normalise_whole(image_uint8))[None, None].to(dev)
    members = tta_member_probs(model_fn, x, tta_batch)[:, 0]
    fused16 = members.mean(0).cpu().numpy().astype(np.float16)
    del x, members
    return fused16


def run(args, folds, seeds, runs_root: Path, n_pairs: int | None) -> pd.DataFrame:
    import torch

    from ours.predict import load_model
    from reliable_sem.core import Dataset

    dataset = Dataset(ROOT / "data/processed")
    specimen_of = {r["roi"]: r["specimen"] for r in dataset.regions}
    nl_crop = {r["roi"]: r["crop_yxhw"] for r in dataset.regions}
    manifest = pd.read_csv(ROOT / "results/other_sem/manifest.csv")
    downloads = pd.read_csv(ROOT / "results/other_sem/downloads.csv")
    mc = pd.read_csv(ROOT / "results/other_sem/mask_check.csv")
    palette = ose.read_palette(ROOT / "data/raw/Classes.txt")
    ose.verify_downloads(downloads)
    meta = manifest.set_index("file_id")
    mcx = mc.set_index("file_id")
    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    dev = torch.device(args.device if use_cuda else "cpu")
    if not use_cuda and args.threads:
        torch.set_num_threads(args.threads)
    rows = []
    for fold in folds:
        specimen = fold.split("_", 1)[1]
        pairs = fast_slow_pairs(manifest, mc, specimen)[:n_pairs]
        prepared = {}
        for fid in sorted({f for p in pairs for f in p}):
            img_c, lab_c, crop, frame_hw = ose.prepare_image(fid, mcx.loc[fid], palette)
            if not mcx.loc[fid, "resized"] and crop != nl_crop[meta.loc[fid, "roi"]]:
                raise SystemExit(f"{fid}: crop {crop} != NanoLab crop")
            prepared[fid] = (img_c, lab_c, crop, frame_hw)
        for f, s in pairs:
            if prepared[f][2:] != prepared[s][2:]:
                raise SystemExit(f"files {f} and {s}: frame or crop differ")
        for seed in seeds:
            final = run_dir(runs_root, fold, seed) / "final.pt"
            if seed in FRESH_SEEDS:
                same_config_as_seed0(runs_root, fold, seed)
            if use_cuda:
                ose.wait_for_gpu(args.min_gpu_free_gb)
            model, ck = load_model(final, dev)
            check_checkpoint(ck, fold, seed, specimen, specimen_of)
            sha = sha256_file(final)

            def model_fn(inp):
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                    return model(inp)

            t0 = time.perf_counter()
            with torch.inference_mode():
                for f, s in pairs:
                    r = meta.loc[f]
                    if r.specimen != specimen or meta.loc[s, "specimen"] != specimen:
                        raise SystemExit("fold rule violated")
                    fast16 = predict16(model_fn, prepared[f][0], dev, args.tta_batch)
                    slow16 = predict16(model_fn, prepared[s][0], dev, args.tta_batch)
                    ff, _ = fast_fraction(fast16)
                    sf, _ = fast_fraction(slow16)
                    fu, mode = fused_fraction(fast16, slow16)
                    px = prepared[f][2][2] * prepared[f][2][3]
                    rows.append({
                        "seed": seed, "fold": fold, "specimen": specimen, "roi": r.roi, "sem": r["sem"],
                        "item": f"{f}+{s}", "fast_file_id": f, "slow_file_id": s,
                        "fast_fraction": ff, "slow_fraction": sf, "fused_fraction": fu, "fused_mode": mode,
                        "reference_fraction": float(prepared[f][1].mean()),
                        "cost_fast": float(r.dwell_s) * 1e6 * px, "cost_slow": float(meta.loc[s, "dwell_s"]) * 1e6 * px,
                        "device": dev.type, "checkpoint_sha256": sha})
                    del fast16, slow16
            print(f"{fold} seed {seed}: {len(pairs)} fast/slow pairs in {time.perf_counter() - t0:.0f} s "
                  f"on {dev.type}", flush=True)
            del model, ck
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
        del prepared
        gc.collect()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- check against E12


def compare_with_e12(res: pd.DataFrame, seed: int) -> tuple[list[str], bool]:
    """This script's seed-k fractions against E12's stored ones: fast and slow fractions from
    results/other_sem/roi_results.csv, fused fraction and mode from E12's rows. Pass if every difference is at
    most CHECK_TOL_PP points and the fusion modes agree."""
    o = pd.read_csv(OTHER_ROWS)
    o = o[o.seed == seed].set_index("file_id")
    e12 = pd.read_csv(E12_ROWS)
    e12 = e12[e12.tau_pp == 2.5].set_index("item")
    d_fast = (res.fast_fraction - o.loc[res.fast_file_id, "predicted_fraction"].to_numpy()).abs() * 100
    d_slow = (res.slow_fraction - o.loc[res.slow_file_id, "predicted_fraction"].to_numpy()).abs() * 100
    d_fused = (res.fused_fraction - e12.loc[res["item"], f"fused_fraction_seed{seed}"].to_numpy()).abs() * 100
    d_ref = (res.reference_fraction - e12.loc[res["item"], "reference_fraction"].to_numpy()).abs() * 100
    modes = (res.fused_mode.to_numpy() == e12.loc[res["item"], f"fused_mode_seed{seed}"].to_numpy())
    ok = bool(max(d_fast.max(), d_slow.max(), d_fused.max()) <= CHECK_TOL_PP and modes.all() and d_ref.max() == 0)
    lines = ["| Quantity | Pairs | Exactly equal | Largest difference (points) |", "|---|---|---|---|"]
    for name, d in (("fast fraction (vs results/other_sem/roi_results.csv)", d_fast),
                    ("slow fraction (vs results/other_sem/roi_results.csv)", d_slow),
                    ("fused fast+slow fraction (vs E12 rows)", d_fused),
                    ("reference fraction (vs E12 rows)", d_ref)):
        lines.append(f"| {name} | {len(d)} | {int((d == 0).sum())} | {d.max():.6f} |")
    lines += ["", f"Fusion modes identical: {bool(modes.all())}. Allowed difference: {CHECK_TOL_PP} points "
              "(reference fraction: exactly equal)."]
    return lines, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="seed 0 of --check-fold on --check-pairs pairs, vs E12")
    ap.add_argument("--check-fold", default="outer_AsCast")
    ap.add_argument("--check-seed", type=int, default=0)
    ap.add_argument("--check-pairs", type=int, default=3)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads when not on the GPU")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    a = ap.parse_args(argv)
    runs_root = ROOT / a.runs
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check:
        if a.check_seed in FRESH_SEEDS:
            raise SystemExit("the check uses a seed E12 already has (0, 1 or 2)")
        t0 = time.perf_counter()
        res = run(a, [a.check_fold], (a.check_seed,), runs_root, a.check_pairs)
        lines, ok = compare_with_e12(res, a.check_seed)
        dev = res.device.iloc[0]
        md = [f"# E23 prediction code on an E12 model ({a.check_fold}, seed {a.check_seed}, "
              f"{len(res)} fast/slow pair{'s' if len(res) != 1 else ''})", "",
              "`scripts/e23_other_sem_predict.py --check`: the E23 inference path on a model whose other-microscope "
              "fractions E12 stored, compared with them. Run before any fresh model was evaluated.", "", *lines, "",
              f"Device: {dev}. Result: {'PASS' if ok else 'FAIL'} ({time.perf_counter() - t0:.0f} s)."]
        if dev != "cuda":
            md += ["", "Note: E12's fractions were computed on the GPU with float16 autocast; on the CPU the network "
                   "runs in float32, so pixels with a probability very close to 0.5 can fall on the other side of "
                   "the threshold. A CPU run checks the code path only; the check that counts is the GPU run."]
        CHECK_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))
        return 0 if ok else 1
    missing = nine_models_ready(runs_root)
    if missing:
        raise SystemExit("not all nine fresh models are ready; missing: " + ", ".join(missing))
    res = run(a, [f"outer_{s}" for s in ose.SPECIMENS], FRESH_SEEDS, runs_root, None)
    if len(res) != 35 * len(FRESH_SEEDS) or res.groupby("item").seed.nunique().ne(len(FRESH_SEEDS)).any():
        raise SystemExit(f"expected 35 pairs x 3 seeds, got {len(res)} rows")
    res.sort_values(["seed", "specimen", "roi", "sem"]).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(res)} rows; no maps stored)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
