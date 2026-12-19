"""Wei experimental transfer: single run of the FROZEN method per config/wei_protocol.json.

Read-only use of the frozen project (michack3/src, michack3/starter/src); every output goes to
michack3_wei/outputs/wei_eval. Asserts the protocol hash, frozen-config hash and method-code hashes.
Refuses to run twice (one-shot rule): aborts if the output folder already exists.
Run: py31314 python -I -B scripts/w04_wei_eval.py
Optional path arguments (portability edit after the run; defaults = the paths used in the original run):
  --core DIR        frozen project root (default ../michack3; or the extracted trust_atoms_submission)
  --data DIR        prepared Wei data from w01 (default data/prepared/wei-experimental)
  --out DIR         new output folder (default outputs/wei_eval; must not exist)
  --import-log FILE w01 import log (default logs/w01_import.json)
The as-run version is kept in scripts/as_run/.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--core", type=Path, default=W.parent / "michack3")
ap.add_argument("--data", type=Path, default=W / "data/prepared/wei-experimental")
ap.add_argument("--out", type=Path, default=W / "outputs/wei_eval")
ap.add_argument("--import-log", type=Path, default=W / "logs/w01_import.json")
A = ap.parse_args()
FROZEN = A.core.resolve()
sys.path.insert(0, str(FROZEN / "src"))
from trust_atoms import core, pipeline as pl, posthoc as ph, reliability as rel  # noqa: E402
from atoms_challenge.data import read_sample  # noqa: E402
from atoms_challenge.metrics import pooled  # noqa: E402

T0 = time.time()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
PROTO = W / "config/wei_protocol.json"
assert sha(PROTO) == (W / "config/wei_protocol.sha256").read_text().split()[0] == \
    "710c4727c76946bf252643e3df72b37e98c90bed4a4d3fb6f2dd033d7bb05c5f", "protocol changed"
proto = json.loads(PROTO.read_text())
fr = proto["frozen_references"]
assert sha(FROZEN / "config/frozen_config.json") == fr["frozen_config_sha256"]
assert sha(FROZEN / "FREEZE_MANIFEST.json") == fr["freeze_v4_manifest_sha256"]
cfg = json.loads((FROZEN / "config/frozen_config.json").read_text())
for p, h in cfg["method_code_sha256"].items():
    assert sha(FROZEN / p) == h, f"method code changed: {p}"
for p, h in fr["method_code_sha256"].items():
    assert sha(FROZEN / p) == h, f"method code changed: {p}"
FINAL = cfg["selected_method"]["name"]
assert FINAL == "gaussian_only"
imp = json.loads(A.import_log.read_text())
ovl = json.loads((W / "logs/w03_overlay_review.json").read_text())
assert imp["integrity_ok"] is True
assert ovl["n_flagged"] / 94 <= 0.2

DATA, SPLIT = A.data.resolve(), "test"
OUT = A.out.resolve()
if OUT.exists():
    sys.exit(f"one-shot rule: {OUT} already exists; refusing to rerun")
OUT.mkdir(parents=True)

rows, views, det = pl.detect_split(DATA, SPLIT, OUT / "view_predictions.csv")
assert len(rows) == 94
meta = {r["image_id"]: r for r in rows}
n_groups = len({r["group_id"] for r in rows})
matches = pl.all_matches(views)
scores = pl.all_scores(views, matches)
for k, s in scores.items():
    s["raw_count"] = -float(s["n_raw"])
outputs = pl.method_outputs(views, matches)
off_g = {k: s["official_gaussian"] for k, s in scores.items()}
off_r = {k: s["official_raw"] for k, s in scores.items()}
print(f"detection done {time.time() - T0:.0f}s", flush=True)

table, per_image = {}, {}
for m in ("gaussian_only", "raw", "union"):
    table[m], per_image[m] = pl.score_method(DATA, SPLIT, rows, outputs[m], off_r if m == "raw" else off_g, OUT / "methods" / m)
    table[m]["grouped_bootstrap_ci"] = rel.pooled_grouped_ci(per_image[m])
final_per = per_image[FINAL]
assert all("mean_error_nm" in r for r in final_per)

SCORES = rel.SCORES + ["raw_count"]
relres = {}
for s in SCORES:
    smap = {k: scores[k][s] for k in scores}
    pl.write_predictions(OUT / "final" / s / "predictions.csv", rows, outputs[FINAL], smap)
    relres[s] = {"official_curve": rel.curve_with_scores(final_per, smap),
                 "fine_curve": rel.curve_with_scores(final_per, smap, rel.FINE_FRACTIONS),
                 "ties": rel.tie_stats(smap),
                 "tiebreak_random_official": rel.random_tiebreak_curve(final_per, smap, n=200),
                 "spearman_f1": rel.spearman_grouped(final_per, smap, "f1"),
                 "spearman_mean_error_px": rel.spearman_grouped(final_per, smap, "mean_error_px"),
                 "spearman_mean_error_nm": rel.spearman_grouped(final_per, smap, "mean_error_nm")}
relres["random"] = {"official_curve": rel.random_ranking_curve(final_per),
                    "fine_curve": rel.random_ranking_curve(final_per, n=200, fractions=rel.FINE_FRACTIONS)}


def paired_diff(rows_, sa, sb, outcome="f1", n_boot=2000, seed=20261218):
    """Paired grouped bootstrap of rho(sa,outcome)-rho(sb,outcome); same group resample for both."""
    x1 = np.array([scores[r["image_id"]][sa] for r in rows_], float)
    x2 = np.array([scores[r["image_id"]][sb] for r in rows_], float)
    y = np.array([r[outcome] for r in rows_], float)
    g = np.array([r["group_id"] for r in rows_])
    groups = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in groups}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        t = np.concatenate([idx[k] for k in rng.choice(groups, len(groups), replace=True)])
        d.append(rel._spearman(x1[t], y[t]) - rel._spearman(x2[t], y[t]))
    d = np.array(d); d = d[np.isfinite(d)]
    return {"diff": rel._spearman(x1, y) - rel._spearman(x2, y),
            "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "n_boot_valid": int(len(d)), "seed": seed, "n_groups": int(len(groups))}


paired = {"agreement_minus_official_gaussian": paired_diff(final_per, "agreement", "official_gaussian"),
          "combined_minus_official_gaussian_(context)": paired_diff(final_per, "combined", "official_gaussian")}

# primary endpoint 3: failure rate at 25% coverage
n_fail = sum(r["f1"] < rel.MIN_F1 for r in final_per)
assessable = n_fail >= 5 and (len(final_per) - n_fail) >= 5
at25 = {s: next(c for c in relres[s]["official_curve"] if abs(c["requested_coverage"] - 0.25) < 1e-9)
        for s in SCORES + ["random"]}
verdict = {
    "n_failures": n_fail, "n_non_failures": len(final_per) - n_fail, "base_failure_rate": n_fail / len(final_per),
    "failure_ranking_assessable": assessable,
    "agreement_supported": relres["agreement"]["spearman_f1"]["ci_low"] > 0,
    "agreement_better_than_official_gaussian": paired["agreement_minus_official_gaussian"]["ci_low"] > 0,
    "failure_rate_at_25pct": {s: {"accepted_images": at25[s]["accepted_images"],
                                  "accepted_failure_rate": at25[s]["accepted_failure_rate"]} for s in at25},
    "rho_f1": {s: {k: relres[s]["spearman_f1"][k] for k in ("rho", "ci_low", "ci_high")} for s in SCORES},
}

# strata (Material_orientation from w02), saturation, column-level
md = {}
with (W / "data/wei_metadata.csv").open(newline="", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        md["wei-" + r["key"]] = r
strat_field = json.loads((W / "logs/w02_metadata.json").read_text())["stratum_field"]
by_s = defaultdict(list)
for r in final_per:
    by_s[md[r["image_id"]][strat_field]].append(r)
strata = {k: {**pooled(v), "n_images": len(v), "n_groups": len({x["group_id"] for x in v}),
              "n_failures": sum(x["f1"] < rel.MIN_F1 for x in v),
              "mean_scores": {s: float(np.mean([scores[x["image_id"]][s] for x in v])) for s in SCORES}}
          for k, v in sorted(by_s.items())}

acc = {v: defaultdict(list) for v in ("raw", "gaussian")}
noise_info = {}
for r in rows:
    img, truth = read_sample(DATA, r)
    noise_info[r["image_id"]] = ph.official_noise(img)
    ca = ph.column_arrays(views[r["image_id"]], matches[r["image_id"]], truth)
    for v in ca:
        for key, arr in ca[v].items():
            acc[v][key].append(arr)
acc = {v: {k: np.concatenate(a) for k, a in d.items()} for v, d in acc.items()}
col = ph.column_summary(acc)
f1_of = {x["image_id"]: x["f1"] for x in final_per}
sat_ids = [k for k in scores if noise_info[k]["noise"] == 0.0 or scores[k]["official_gaussian"] >= 1 - 1e-6]
saturation = {"n_images_noise_eq_0": sum(v["noise"] == 0.0 for v in noise_info.values()),
              "n_images_official_gaussian_ge_1-1e-6": sum(s["official_gaussian"] >= 1 - 1e-6 for s in scores.values()),
              "n_saturated_union": len(sat_ids), "saturated_failures": sum(f1_of[k] < rel.MIN_F1 for k in sat_ids),
              "noise_estimate_quantiles": {q: float(np.percentile([v["noise"] for v in noise_info.values()], q)) for q in (0, 5, 50, 95, 100)}}
rank = {s: {k: i + 1 for i, k in enumerate(sorted(scores, key=lambda k: (-scores[k][s], k)))} for s in SCORES}
failures = [{"image_id": x["image_id"], "stratum": md[x["image_id"]][strat_field], "f1": x["f1"],
             "official_noise": noise_info[x["image_id"]]["noise"], **{s: scores[x["image_id"]][s] for s in SCORES},
             **{f"rank_{s}": rank[s][x["image_id"]] for s in SCORES}} for x in final_per if x["f1"] < rel.MIN_F1]
def write_csv_utf8(path, rows_):
    """core.write_csv with explicit UTF-8 (Wei material names contain non-cp1252 characters)."""
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_[0]))
        w.writeheader()
        w.writerows(rows_)


write_csv_utf8(OUT / "per_image_final.csv",
               [{"image_id": x["image_id"], "group_id": x["group_id"], "stratum": md[x["image_id"]][strat_field],
                 "pixel_size_nm": meta[x["image_id"]]["pixel_size_nm"],
                 **{f"final_{c}": x[c] for c in ("tp", "fp", "fn", "f1", "mean_error_px", "mean_error_nm")},
                 "final_failure": x["f1"] < rel.MIN_F1, **scores[x["image_id"]],
                 **{f"img_{k}": v for k, v in noise_info[x["image_id"]].items()}} for x in final_per])
res = {"protocol_sha256": sha(PROTO), "frozen_config_sha256": sha(FROZEN / "config/frozen_config.json"),
       "freeze_v4_manifest_sha256": sha(FROZEN / "FREEZE_MANIFEST.json"),
       "n_images": len(rows), "n_groups": n_groups, "stratum_field": strat_field, "n_strata": len(strata),
       "overlay_flagged": ovl["flagged_misregistered"], "sensitivity_without_flagged": "not applicable (0 flagged)",
       "verdict": verdict, "paired_rho_difference_f1": paired, "detection": det, "methods_table": table,
       "reliability": relres, "per_stratum": strata, "failures": failures, "saturation": saturation,
       "column_level": col,
       "cross_view_pooled": {k: int(sum(s[k] for s in scores.values())) for k in ("n_raw", "n_gaussian", "n_matched", "n_raw_only", "n_gaussian_only")},
       "deviations": ["run 1 aborted at the final per_image_final.csv write (UnicodeEncodeError: cp1252 default encoding of the frozen core.write_csv cannot encode U+FF09 in a Wei material name) before any result was printed or saved; folder kept as outputs/wei_eval_aborted_run1 (partial CSV removed); writer switched to explicit UTF-8 and the run repeated from scratch with identical method; detection CSV hash compared with run 1",
                      "paired-difference bootstrap seed not named in the protocol ('frozen seed'); the frozen spearman_grouped seed 20261218 is used"],
       "python": sys.version, "runtime_s": round(time.time() - T0, 1)}
pl.dump(OUT / "wei_results.json", res)
print(json.dumps({"runtime_s": res["runtime_s"], **{k: verdict[k] for k in
      ("n_failures", "failure_ranking_assessable", "agreement_supported", "agreement_better_than_official_gaussian")}}))
