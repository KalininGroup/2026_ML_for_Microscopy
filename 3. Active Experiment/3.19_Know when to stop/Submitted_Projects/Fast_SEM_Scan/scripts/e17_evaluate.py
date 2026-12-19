"""E17 (post hoc): predict with the 9 E17 outer models (extra images + painted shells); no training, no tuning.

    .venv/Scripts/python.exe -I -u scripts/e17_evaluate.py --check-starter    # first: the same code on one
                                                     # starter-only model (runs/), against the saved results
    .venv/Scripts/python.exe -I -u scripts/e17_evaluate.py                    # then, once: E17 (runs_e17)

Choices fixed before the run: logs/e17_choices_before_run.md. Everything is imported, not copied: the
prediction loop is scripts/e15_evaluate.py's run() (inference of src/ours/predict.py and
scripts/other_sem_eval.py), the light and dark interior diagnosis and the starter-only check are those of
scripts/e16_evaluate.py. Only the model guard is new: an E17 checkpoint must be of the fold and seed asked for,
trained on the fold's two training specimens only, record its E15 extra images (checked with
e15_extra_images.check_checkpoint_extras: no view of the held-out specimen, no VEGA3 image) and record exactly
e16_shells.SHELL. In --check-starter mode the checkpoint must record neither. Writes only to
results/e17_combined/: e1_roi_results.csv, heldout.csv, other_roi_results.csv, fused_pairs.csv, diagnosis.csv,
provenance.json, or, with --check-starter, starter_check.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
import e16_shells as sh  # noqa: E402
from ours.common import LeakageError  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e16ev = _load_script("e16_evaluate")  # loads scripts/e15_evaluate.py as e16ev.ev
ev = e16ev.ev
_fold_check = e16ev._orig_check_model  # e15_evaluate.check_model before anything replaced it

OUT = ROOT / "results/e17_combined"
CHOICES = "logs/e17_choices_before_run.md"


def check_model_e17(ck: dict, fold: str, seed: int, specimen: str, spec, specimen_of: dict, e15: bool = True) -> None:
    """Fold, seed and training regions as in E15 (the held-out specimen is never among the training regions).
    E17 mode: the E15 extra images (no view of the held-out specimen, no VEGA3) and exactly the E16 shells.
    Starter mode: neither. The e15 argument of the callers is ignored: the mode is check_model_e17.e17."""
    _fold_check(ck, fold, seed, specimen, spec, specimen_of, e15=False)
    s = ck["settings"]
    if check_model_e17.e17:
        ids = ex.check_checkpoint_extras(ck, specimen)  # raises LeakageError on a held-out view or VEGA3
        if not ids:
            raise LeakageError(f"{fold} seed {seed}: checkpoint records an empty extra-image list")
        if s.get("e16_shells") != sh.SHELL:
            raise SystemExit(f"{fold} seed {seed}: checkpoint does not record exactly the E16 shell settings")
        if s.get("e17_shells_on_extra") != "BSE":
            raise SystemExit(f"{fold} seed {seed}: checkpoint does not record the E17 painting of extra BSE images")
    elif "e15_extra_file_ids" in s or "e16_shells" in s:
        raise SystemExit(f"{fold} seed {seed}: an E15/E16/E17 checkpoint where a starter-only one was expected")


check_model_e17.e17 = True


def install_guard(e17: bool) -> None:
    """Every prediction path (ev.run and e16's diagnosis maps) calls ev.check_model: point it at the E17 guard."""
    check_model_e17.e17 = e17
    ev.check_model = check_model_e17


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs_e17")
    ap.add_argument("--check-starter", action="store_true")
    ap.add_argument("--check-fold", default=e16ev.DIAG_FOLD)
    ap.add_argument("--check-seed", type=int, default=0)
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.resolve() != OUT.resolve():
        raise SystemExit(f"refusing to write to {out}: E17 writes only to {OUT}")
    if a.check_starter:
        a.runs = "runs"
    elif Path(a.runs).name != "runs_e17":
        raise SystemExit(f"refusing --runs {a.runs}: E17 models live in runs_e17")
    install_guard(not a.check_starter)
    dataset = Dataset(ROOT / "data/processed")
    use_cuda = torch.cuda.is_available() and a.device.startswith("cuda")
    dev = torch.device(a.device if use_cuda else "cpu")

    res = ev.run(a)  # trained_on_this_instrument: PFIB and Zeiss True for E17 (as E15), False in starter mode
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
    if not a.check_starter or a.check_fold == e16ev.DIAG_FOLD:
        diag_maps = e16ev.predict_diag_maps(ROOT / a.runs, seeds, dev, a.tta_batch, dataset)
        e1 = res["e1"].set_index(["seed", "roi", "view"])
        for (s, roi, view), m in diag_maps.items():  # the same map as behind the E1 row?
            same_as_e1[f"{roi} {view} seed{s}"] = (float(np.mean(m.astype(np.float32) > ev.THRESHOLD))
                                                   == float(e1.loc[(s, roi, view), "predicted_fraction"]))
        if not all(same_as_e1.values()):
            print(f"WARNING: diagnosis maps differ from the E1 predictions: {same_as_e1}", flush=True)
    if a.check_starter:
        lines, ok = e16ev.starter_check_lines(res, a.check_fold, a.check_seed, dataset, diag_maps)
        lines[0] = f"# E17 evaluation code on a starter-only model ({a.check_fold}, seed {a.check_seed})"
        lines[2] = ("Run before any E17 model was evaluated. scripts/e17_evaluate.py (the E15 prediction loop and the "
                    "E16 diagnosis, imported) on a starter-only model, compared with the saved starter-only results "
                    "(`results/e1_seeds012`, `results/e3/heldout.csv`, `results/other_sem/roi_results.csv`, "
                    "`results/e12_seed_agreement_rule/other_sem_fast_bse_rows.csv`).")
        if same_as_e1:
            ok &= all(same_as_e1.values())
            lines.insert(-1, f"Diagnosis maps give the E1 fractions exactly: {'yes' if all(same_as_e1.values()) else 'NO'}.")
            lines.insert(-1, "")
            lines[-1] = f"All checks passed: {'yes' if ok else 'NO'}."
        (out / "starter_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.stdout.reconfigure(errors="replace")
        print("\n".join(lines))
        return 0 if ok else 1
    diag = e16ev.diagnosis(dataset, diag_maps)
    diag["model"] = diag["model"].replace({"E16": "E17"})  # e16's diagnosis() names the new models E16
    diag.to_csv(out / "diagnosis.csv", index=False)
    prov = {"models": res["provenance"], "e16_shells": sh.SHELL, "e17_shells_on_extra": "BSE", "choices": CHOICES,
            "diagnosis_maps_equal_to_e1_predictions": same_as_e1}
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"wrote e1_roi_results.csv, heldout.csv, other_roi_results.csv, fused_pairs.csv, diagnosis.csv in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
