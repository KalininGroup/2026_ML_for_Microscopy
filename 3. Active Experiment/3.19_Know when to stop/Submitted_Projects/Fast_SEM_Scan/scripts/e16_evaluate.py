"""E16 (post hoc): predict with the 9 E16 outer models (painted shells); no training, no tuning, no map written.

    .venv/Scripts/python.exe -I -u scripts/e16_evaluate.py                    # E16 models (runs_e16)
    .venv/Scripts/python.exe -I -u scripts/e16_evaluate.py --check-starter    # same code on one starter-only
                                                     # model (runs/), compared with the saved starter results

Choices fixed before the run: logs/e16_choices_before_run.md. The prediction loop is scripts/e15_evaluate.py's
run() (imported, not copied): the same inference as src/ours/predict.py and scripts/other_sem_eval.py, the
same held-out fields, other-microscope images and fast+slow BSE pairs. Only the model guard differs: the
checkpoint must record the E16 shell settings and no extra image. Writes only to results/e16_shells/.

Item 4 of the design (diagnosis on the two Q980_9h_AC Overviews), mirroring the pilot's shell.py: the
labelled carbide of each Overview is split into light and dark by a two-component Gaussian mixture on the
smoothed slow BSE image (9 x 9-eroded interior); the share of light and dark interior missed by the fast
BSE maps (three seeds averaged) is reported, for the starter-only models (cached maps, cache/probs) and
for the E16 models (predicted here; each fast map is checked equal to the one behind the E1 row).

Writes results/e16_shells/{e1_roi_results.csv, heldout.csv, other_roi_results.csv, fused_pairs.csv,
diagnosis.csv, provenance.json}, or, with --check-starter, results/e16_shells/starter_check.md.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e16_shells as sh  # noqa: E402
from ours.common import LeakageError, resolve_fold, run_dir  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load_script("e15_evaluate")  # run(), predict16(), check_model(), check_starter()

OUT = ROOT / "results/e16_shells"
DIAG_FOLD = "outer_Q980_9h_AC"
DIAG_ROIS = ("Q980_9h_AC_Overview_Nital", "Q980_9h_AC_Overview_Vilella")
# The note that led to E16: share of light / dark interior missed on the fast scan, starter-only models.
NOTE_MISS = {"Q980_9h_AC_Overview_Nital": (81, 4), "Q980_9h_AC_Overview_Vilella": (38, 1)}
PILOT_TABLE = ROOT.parents[1] / "04_Reference/zoom_enhance_pilot/shell_table.csv"
DIAG_COLS = ("matrix", "dark", "light", "sep", "label", "light_pts", "light_share_inner", "err_fast", "err_slow",
             "miss_dark", "miss_light", "miss_light_slow", "missed_light_pts")
_orig_check_model = ev.check_model


def check_model_e16(ck: dict, fold: str, seed: int, specimen: str, spec, specimen_of: dict, e15: bool) -> None:
    """e15_evaluate's guard (fold, seed, training regions exclude the specimen), then: an E16 model must record
    exactly the E16 shell settings and no extra image; a starter-only model must record neither."""
    _orig_check_model(ck, fold, seed, specimen, spec, specimen_of, e15=False)
    s = ck["settings"]
    if "e15_extra_file_ids" in s:
        raise LeakageError(f"{fold} seed {seed}: checkpoint was trained with extra images (E15), not E16")
    if check_model_e16.e16 and s.get("e16_shells") != sh.SHELL:
        raise SystemExit(f"{fold} seed {seed}: checkpoint does not record the E16 shell settings")
    if not check_model_e16.e16 and "e16_shells" in s:
        raise SystemExit(f"{fold} seed {seed}: an E16 checkpoint where a starter-only one was expected")


check_model_e16.e16 = True


# ------------------------------------------------------------------ item 4: light and dark interior


def light_dark_split(dataset: Dataset, roi: str) -> dict:
    """As the pilot's shell.py: slow BSE smoothed (sigma 2), 9 x 9-eroded label interior, 2-component
    Gaussian mixture on 20000 interior pixels (generator 0), threshold between the two means."""
    from sklearn.mixture import GaussianMixture

    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    a = cv2.GaussianBlur(dataset.image(roi, "bse_high").astype(np.float32), (0, 0), 2)
    lab = dataset.label(roi) > 0
    inn = cv2.erode(lab.astype(np.uint8), se) > 0
    out = cv2.erode((~lab).astype(np.uint8), se) > 0
    v = a[inn]
    s = np.random.default_rng(0).choice(v, min(20000, v.size), replace=False)[:, None]
    g = GaussianMixture(2, random_state=0).fit(s)
    o = np.argsort(g.means_[:, 0])
    m = g.means_[o, 0]
    sd = np.sqrt(g.covariances_[o, 0, 0])
    t = (m[0] * sd[1] + m[1] * sd[0]) / (sd.sum())
    sep = (m[1] - m[0]) / np.sqrt((sd ** 2).mean())
    light = lab & (a > t)
    dark = lab & ~light
    return {"roi": roi, "lab": lab, "inn": inn, "light": light, "dark": dark, "matrix": float(np.median(a[out])),
            "dark_mean": float(m[0]), "light_mean": float(m[1]), "sep": float(sep)}


def miss_row(split: dict, fast_masks: list, slow_masks: list) -> dict:
    """fast_masks, slow_masks: one boolean map (p > 0.5) per seed. Numbers as in shell.py."""
    lab, inn, light, dark = split["lab"], split["inn"], split["light"], split["dark"]
    ps = np.mean(fast_masks, 0)
    hi = np.mean(slow_masks, 0)
    return {"roi": split["roi"], "matrix": split["matrix"], "dark": split["dark_mean"], "light": split["light_mean"],
            "sep": split["sep"], "label": 100 * lab.mean(), "light_pts": 100 * (light & inn).mean(),
            "light_share_inner": (light & inn).sum() / inn.sum(),
            "err_fast": 100 * (ps.mean() - lab.mean()), "err_slow": 100 * (hi.mean() - lab.mean()),
            "miss_dark": 100 * (1 - ps)[dark & inn].mean(), "miss_light": 100 * (1 - ps)[light & inn].mean(),
            "miss_light_slow": 100 * (1 - hi)[light & inn].mean(),
            "missed_light_pts": 100 * ((1 - ps) * (light & inn)).mean(), "n_seeds": len(fast_masks)}


def cached_masks(fold: str, seeds, roi: str, view: str) -> list:
    return [np.load(ROOT / f"cache/probs/{fold}/seed{s}/{roi}__{view}.npy").astype(np.float32) > 0.5 for s in seeds]


def predict_diag_maps(runs_root: Path, seeds, dev, tta_batch: int, dataset: Dataset) -> dict:
    """(seed, roi, view) -> float16 mean-sigmoid map of the DIAG_FOLD model, for the two Overviews."""
    import torch

    spec = resolve_fold(dataset, DIAG_FOLD)
    specimen_of = {r["roi"]: r["specimen"] for r in dataset.regions}
    use_cuda = dev.type == "cuda"
    maps = {}
    for seed in seeds:
        model, ck = ev.load_model(run_dir(runs_root, DIAG_FOLD, seed) / "final.pt", dev)
        ev.check_model(ck, DIAG_FOLD, seed, "Q980_9h_AC", spec, specimen_of, e15=False)

        def model_fn(inp):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                return model(inp)

        with torch.inference_mode():
            for roi in DIAG_ROIS:
                for view in ("bse_low", "bse_high"):
                    maps[(seed, roi, view)], _ = ev.predict16(model_fn, dataset.image(roi, view), dev, tta_batch)
        del model, ck
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return maps


def diagnosis(dataset: Dataset, e16_maps: dict | None, seeds=(0, 1, 2)) -> pd.DataFrame:
    rows = []
    for roi in DIAG_ROIS:
        split = light_dark_split(dataset, roi)
        rows.append({"model": "starter-only", **miss_row(split, cached_masks(DIAG_FOLD, seeds, roi, "bse_low"),
                                                         cached_masks(DIAG_FOLD, seeds, roi, "bse_high"))})
        if e16_maps is not None:
            fm = [e16_maps[(s, roi, "bse_low")].astype(np.float32) > 0.5 for s in seeds]
            sm = [e16_maps[(s, roi, "bse_high")].astype(np.float32) > 0.5 for s in seeds]
            rows.append({"model": "E16", **miss_row(split, fm, sm)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ check on a starter-only model


def starter_check_lines(res: dict, fold: str, seed: int, dataset: Dataset, diag_maps: dict | None) -> tuple[list, bool]:
    lines = ev.check_starter(res, fold, seed)
    lines[0] = f"# E16 evaluation code on a starter-only model ({fold}, seed {seed})"
    lines[2] = ("Run before any E16 model was evaluated. scripts/e16_evaluate.py (which calls the E15 prediction "
                "loop) on a starter-only model, compared with the saved starter-only results (`results/e1_seeds012`, "
                "`results/e3/heldout.csv`, `results/other_sem/roi_results.csv`, "
                "`results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv`).")
    ok = all(r.split("|")[2].strip() == r.split("|")[3].strip() for r in lines if r.startswith("| ") and
             r.split("|")[2].strip().isdigit()) and lines[-1].endswith("True.")
    lines += ["", "## Item 4 (light and dark carbide interior, Q980_9h_AC Overviews)", ""]
    if diag_maps is not None:
        lines += ["| Overview, view | Pixels | Fresh map equal to cached map | Largest difference |", "|---|---|---|---|"]
        for (s, roi, view), m in sorted(diag_maps.items()):
            c = np.load(ROOT / f"cache/probs/{fold}/seed{s}/{roi}__{view}.npy")
            same = int((m == c).sum())
            ok &= same == m.size
            lines.append(f"| {roi} {view} (seed {s}) | {m.size} | {same} | "
                         f"{float(np.abs(m.astype(np.float32) - c.astype(np.float32)).max()):.6f} |")
    else:
        lines.append(f"(fresh maps not compared: the check fold is not {DIAG_FOLD})")
    diag = diagnosis(dataset, None)
    lines += ["", "Starter-only diagnosis from the cached maps (three seeds), as the note that led to E16 "
              "(light / dark interior missed on the fast scan: 81 % and 38 % against 4 % and 1 %):", "",
              "| Overview | Light interior missed (%) | Dark interior missed (%) | Rounds as the note |", "|---|---|---|---|"]
    for r in diag.itertuples():
        light_n, dark_n = NOTE_MISS[r.roi]
        same = round(r.miss_light) == light_n and round(r.miss_dark) == dark_n
        ok &= same
        lines.append(f"| {r.roi} | {r.miss_light:.2f} | {r.miss_dark:.2f} | {'yes' if same else 'NO'} |")
    if PILOT_TABLE.exists():
        pilot = pd.read_csv(PILOT_TABLE).set_index("roi")
        worst = max(abs(float(getattr(r, c)) - float(pilot.loc[r.roi, c])) / max(1.0, abs(float(pilot.loc[r.roi, c])))
                    for r in diag.itertuples() for c in DIAG_COLS)
        ok &= worst < 1e-5
        lines += ["", f"Every diagnosis column against the pilot's `shell_table.csv` (written with float32 rounding): "
                  f"largest relative difference {worst:.1e}."]
    lines += ["", f"All checks passed: {'yes' if ok else 'NO'}."]
    return lines, ok


# ------------------------------------------------------------------ main


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs_e16")
    ap.add_argument("--check-starter", action="store_true")
    ap.add_argument("--check-fold", default=DIAG_FOLD)
    ap.add_argument("--check-seed", type=int, default=0)
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.resolve() != OUT.resolve() and out.resolve().is_relative_to((ROOT / "results").resolve()):
        raise SystemExit(f"refusing to write to {out}: E16 writes only to {OUT}")
    if a.check_starter:
        a.runs = "runs"
    check_model_e16.e16 = not a.check_starter
    ev.check_model = check_model_e16
    dataset = Dataset(ROOT / "data/processed")
    use_cuda = torch.cuda.is_available() and a.device.startswith("cuda")
    dev = torch.device(a.device if use_cuda else "cpu")

    res = ev.run(a)
    res["other"]["trained_on_this_instrument"] = False  # neither E16 nor the starter-only models saw another SEM
    out.mkdir(parents=True, exist_ok=True)
    if not a.check_starter:  # the fractions first, so a later failure cannot lose them
        if len(res["e1"]) != 12 * 4 * 3 or len(res["heldout"]) != 12 * 2 * 3:
            raise SystemExit("unexpected number of held-out rows")
        if res["other"].file_id.nunique() != 189 or len(res["pairs"]) != 35 * 3:
            raise SystemExit("unexpected number of other-microscope rows")
        res["e1"].to_csv(out / "e1_roi_results.csv", index=False)
        res["heldout"].to_csv(out / "heldout.csv", index=False)
        res["other"].sort_values(["seed", "specimen", "roi", "sem", "detector", "dwell_cat"]).to_csv(
            out / "other_roi_results.csv", index=False)
        res["pairs"].to_csv(out / "fused_pairs.csv", index=False)
    seeds = (a.check_seed,) if a.check_starter else ev.SEEDS
    diag_maps, same_as_e1 = None, {}
    if not a.check_starter or a.check_fold == DIAG_FOLD:
        diag_maps = predict_diag_maps(ROOT / a.runs, seeds, dev, a.tta_batch, dataset)
        e1 = res["e1"].set_index(["seed", "roi", "view"])
        for (s, roi, view), m in diag_maps.items():  # the same map as behind the E1 row?
            same_as_e1[f"{roi} {view} seed{s}"] = (float(np.mean(m.astype(np.float32) > ev.THRESHOLD))
                                                   == float(e1.loc[(s, roi, view), "predicted_fraction"]))
        if not all(same_as_e1.values()):
            print(f"WARNING: diagnosis maps differ from the E1 predictions: {same_as_e1}", flush=True)
    if a.check_starter:
        lines, ok = starter_check_lines(res, a.check_fold, a.check_seed, dataset, diag_maps)
        if same_as_e1:
            ok &= all(same_as_e1.values())
            lines.insert(-1, f"Diagnosis maps give the E1 fractions exactly: {'yes' if all(same_as_e1.values()) else 'NO'}.")
            lines.insert(-1, "")
            lines[-1] = f"All checks passed: {'yes' if ok else 'NO'}."
        (out / "starter_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.stdout.reconfigure(errors="replace")
        print("\n".join(lines))
        return 0 if ok else 1
    diagnosis(dataset, diag_maps).to_csv(out / "diagnosis.csv", index=False)
    prov = {"models": res["provenance"], "e16_shells": sh.SHELL, "choices": "logs/e16_choices_before_run.md",
            "diagnosis_maps_equal_to_e1_predictions": same_as_e1}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"wrote e1_roi_results.csv, heldout.csv, other_roi_results.csv, fused_pairs.csv, diagnosis.csv in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
