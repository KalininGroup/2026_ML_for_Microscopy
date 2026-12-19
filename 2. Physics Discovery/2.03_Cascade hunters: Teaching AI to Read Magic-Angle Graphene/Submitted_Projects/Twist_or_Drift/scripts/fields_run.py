"""Orbital-field SHAPE study: training-temperature preview, confirmatory run and registered sensitivities.

    python scripts/fields_run.py --preview            # before the stamp; never opens HF/HF2 at 46.4 K
    python scripts/fields_run.py --confirm            # primary analysis -> results/fields_shape/confirm.json
    python scripts/fields_run.py --sens all           # or a comma-separated list of names; --part i/n splits the list

Inputs: --runs (folder written by fields_collect.py) and --data (challenge data, or CASCADE_HUNTERS_DATA).
"""
import json
import subprocess
import time

import numpy as np

from fields_common import (OUT, SCHEMES, T_TEST, T_TRAIN, TARGETS, analyse, build, dump, load_run, parser, qmc_padded,
                           run_name, sha256, tv, w1)

CONFIGS = {  # registered sensitivity analyses (PREREG_SHAPE.md, Section 8); "primary" is the confirmatory analysis
    "primary": {}, "kappa0.5": {"kappa": 0.5}, "kappa2": {"kappa": 2.0}, "window75": {"half": 75.0},
    "raw": {"smooth": 0.0}, "smooth3": {"smooth": 3.0}, "rows_interp": {"rows": "interp"},
    "family_warp": {"family": "warp"}, "family_shift": {"family": "shift"}, "family_saw": {"family": "warp+saw"},
    "family_nearest": {"family": "warpnn+shift"}, "metric_w1": {"metric": "w1"}, "shift5": {"shift_max": 5.0},
    "shift20": {"shift_max": 20.0}}


def scales(data, src, Qpad, targets, metric, smooth, preview):
    """Reference scales on the same rows, window and metric: temperature change of the reference and of every scheme,
    cross-temperature costs, and the particle-hole self-inconsistency of the CT-QMC tables."""
    g, dist = src["LMF"][T_TRAIN].grid, {"tv": tv, "w1": w1}[metric]
    Qw = {T: g.window(Qpad[T]) for T in Qpad}
    P = {(S, T): g.window(src[S][T].at(targets)[0]) for S in src for T in (T_TRAIN, T_TEST)}
    out = {"qmc_temperature_change": float(dist(Qw[T_TRAIN], Qw[T_TEST]).mean()),
           "scheme_temperature_change": {S: float(dist(P[S, T_TRAIN], P[S, T_TEST]).mean()) for S in src},
           "train_scheme_vs_test_qmc": {S: float(dist(P[S, T_TRAIN], Qw[T_TEST]).mean()) for S in src},
           "test_scheme_vs_train_qmc": {S: float(dist(P[S, T_TEST], Qw[T_TRAIN]).mean()) for S in src},
           "qmc_particle_hole_inconsistency": {}}
    for T in (T_TRAIN, T_TEST):
        neg = qmc_padded(data, T_TRAIN if preview else T, -np.asarray(targets), g, smooth)
        ok = np.isfinite(neg).all(axis=1)
        d = dist(Qw[T][ok], g.window(neg[ok][:, ::-1]))
        out["qmc_particle_hole_inconsistency"][str(T)] = {"mean": float(d.mean()), "n_rows": int(ok.sum())}
    return out


def run_config(name, a, preview=False):
    cfg = dict(CONFIGS[name])
    family, metric = cfg.pop("family", "warp+shift"), cfg.pop("metric", "tv")
    t0 = time.time()
    src, Qpad, targets = build(a.runs, a.data, SCHEMES, preview=preview, **cfg)
    res = analyse(src, Qpad, targets, family, metric)
    res["config"] = {"name": name, "kappa": 1.0, "half": 40.0, "smooth": 1.5, "shift_max": 10.0, "rows": "strict",
                     **CONFIGS[name], "family": family, "metric": metric, "preview": preview}
    res["scales"] = scales(a.data, src, Qpad, targets, metric, res["config"]["smooth"], preview)
    res["dropped_targets"] = [float(t) for t in TARGETS if not np.any(np.abs(targets - t) < 1e-9)]
    res["not_converged"] = {run_name(S, T): load_run(a.runs, S, T)["not_converged"] for S in SCHEMES
                            for T in ((T_TRAIN,) if preview and S != "LMF" else (T_TRAIN, T_TEST))}
    res["inputs_sha256"] = {k: v["sha256"]["spectrum.npz"] for k, v in json.loads((OUT / "inputs.json").read_text()).items()}
    res["utc"] = subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip()
    res["seconds"] = round(time.time() - t0, 1)
    return res


def show(res):
    tt = str(T_TEST)
    print(f"[{res['config']['name']}] rows {res['n_rows']}  cost c0:",
          {S: round(v[tt], 4) for S, v in res["cost"]["c0"].items()})
    for S, r in res["schemes"].items():
        print(f"  {S}: {r['verdict']} |", " ".join(f"{k} {r[tt][k]['mean']:+.4f}" for k in ("anch", "cal", "disp", "shape",
                                                                                          "prof", "self")))


def main():
    p = parser(__doc__)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--sens", default="")
    p.add_argument("--part", default="0/1")
    a = p.parse_args()
    if a.preview:
        res = run_config("primary", a, preview=True)
        dump(res, OUT / "train_preview.json")
        show(res)
        return
    stamp = OUT / "prereg_stamp.json"
    assert stamp.exists(), "the protocol must be stamped before a run that reads the blind spectra"
    if a.confirm:
        res = run_config("primary", a)
        res["prereg_sha256"] = json.loads(stamp.read_text())["sha256"]["results/fields_shape/PREREG_SHAPE.md"]
        dump(res, OUT / "confirm.json")
        show(res)
    if a.sens:
        names = [n for n in CONFIGS if n != "primary"] if a.sens == "all" else a.sens.split(",")
        i, n = (int(v) for v in a.part.split("/"))
        for name in names[i::n]:
            res = run_config(name, a)
            del res["rows"]
            dump(res, OUT / "sens" / f"{name}.json")
            show(res)


if __name__ == "__main__":
    main()
