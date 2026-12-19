"""E19: score the new-metal predictions (pixel counts from scripts/e19_predict.py). CPU; reads no SEM image.

    .venv/Scripts/python.exe -I scripts/e19_score.py

Fixed in logs/e19_choices_before_run.md (not changed here): models starter-only (primary), E15, E16, E17; image
fraction = mean over its four 1024 crops; each fold is one reader (its three trainings); accept if the three
fractions agree within 2.5 pp; second rule: accept if all nine models of a set agree within 2.5 pp; wrong accept =
accepted and more than 5 pp off; reference = carbide + shell, unsure pixels out of fraction and IoU, also without
the shell; comparisons: the starter's Otsu and fitted threshold and the mean training fraction; reading:
"transfers" = starter-only mean error at most 5 pp, mean IoU at least 0.6 and no wrong accept by the
three-trainings rule in any reader; "fails safely" = does not transfer, at most one wrong accept in all;
otherwise "fails".

Details the note leaves open, fixed here before any label or prediction exists (16 Dec 2026):
- A crop's fraction (prediction and reference alike) is over its valid (not unsure) pixels; a crop with no valid
  pixel is left out of both. The image fraction and reference are the means over the remaining crops.
- Image IoU is pooled over the four crops (sum of intersections / sum of unions, valid pixels; 1 if both empty,
  as the starter's iou()). Crop IoU is reported too.
- A reader's estimate is the mean of its three image fractions (as E12); its range is max - min. Its IoU is the
  mean of its three models' image IoUs. The nine-model rule's estimate is the mean of the nine fractions.
- "Mean error" and "mean IoU" in the reading: plain mean over the scored images per reader, then over the three
  readers. "Wrong accept in all" = the sum over the three readers. Single-model errors are reported next to them.
- Relative error = |error| / reference (%), not defined for a reference of 0.
- Baselines: one threshold model per fold (the fold's 8 training fields), image fraction as for the models; mean
  and range over the three folds. The training mean is the fold's mean training fraction.
- The verdict is computed for the starter-only set; the same three words for E15, E16 and E17 are descriptive.
- Label noise: when a second labeller finished an image, the difference between people (reference fraction and
  IoU, unsure of either left out, scripts/e19_labels.py's comparison) and each set's errors against them.
Writes results/e19_new_metal/{score_crops.csv, score_images.csv, score_readers.csv, score_nine.csv, summary.md,
numbers.json}.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e19_predict as P  # noqa: E402  (the label guard, the sets and the crop layout)

TAU_PP, TOL_PP = 2.5, 5.0
READING = {"mean_error_at_most_pp": 5.0, "mean_iou_at_least": 0.6, "wrong_accepts_any_reader": 0,
           "fails_safely_at_most_wrong": 1}
SET_NAME = {"starter": "starter-only", "e15": "E15", "e16": "E16", "e17": "E17"}
IMAGE_KEYS = ["set", "fold", "seed", "page_id", "row"]


def iou_of(inter, union) -> float:
    return float(inter / union) if union else 1.0


# ---------------------------------------------------------------- crops and images


def crop_table(counts: pd.DataFrame, key_cols) -> pd.DataFrame:
    c = counts[counts.n_valid > 0].copy()
    c["fraction"] = c.n_pred_valid / c.n_valid
    c["reference"] = c.n_ref / c.n_valid
    c["reference_carbide"] = c.n_ref_carbide / c.n_valid
    c["signed_error_pp"] = 100 * (c.fraction - c.reference)
    c["error_pp"] = c.signed_error_pp.abs()
    c["iou"] = [iou_of(i, u) for i, u in zip(c.n_inter, c.n_union)]
    return c[[*key_cols, "labeller", "crop", "fraction", "reference", "reference_carbide", "signed_error_pp", "error_pp",
              "iou", "n_valid"]]


def image_table(counts: pd.DataFrame, key_cols) -> pd.DataFrame:
    """One row per model (or baseline) and image: mean over valid crops; IoU pooled over the crops."""
    c = counts[counts.n_valid > 0].copy()
    c["f"] = c.n_pred_valid / c.n_valid
    c["r"] = c.n_ref / c.n_valid
    c["rc"] = c.n_ref_carbide / c.n_valid
    g = c.groupby([*key_cols, "labeller"], sort=True)
    t = g.agg(fraction=("f", "mean"), reference=("r", "mean"), reference_carbide=("rc", "mean"), crops=("crop", "nunique"),
              inter=("n_inter", "sum"), union=("n_union", "sum"), inter_c=("n_inter_c", "sum"),
              union_c=("n_union_c", "sum")).reset_index()
    t["iou"] = [iou_of(i, u) for i, u in zip(t.inter, t.union)]
    t["iou_carbide"] = [iou_of(i, u) for i, u in zip(t.inter_c, t.union_c)]
    t["signed_error_pp"] = 100 * (t.fraction - t.reference)
    t["error_pp"] = t.signed_error_pp.abs()
    t["error_carbide_pp"] = (100 * (t.fraction - t.reference_carbide)).abs()
    t["relative_error_pct"] = np.where(t.reference > 0, 100 * (t.fraction - t.reference).abs() / t.reference.where(t.reference > 0), np.nan)
    return t.drop(columns=["inter", "union", "inter_c", "union_c"])


# ---------------------------------------------------------------- the two agreement rules


def rule_rows(img: pd.DataFrame, by, n_models: int) -> pd.DataFrame:
    """by: grouping columns of one decision (a reader: set, fold, page_id; nine models: set, page_id)."""
    out = []
    for key, g in img.groupby(by, sort=True):
        if len(g) != n_models:
            raise SystemExit(f"{key}: {len(g)} models, expected {n_models}")
        if g.reference.nunique() != 1:
            raise SystemExit(f"{key}: references differ between models")
        est, ref = float(g.fraction.mean()), float(g.reference.iloc[0])
        rng = 100 * float(g.fraction.max() - g.fraction.min())
        err = 100 * abs(est - ref)
        acc = rng <= TAU_PP
        out.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "row": int(g.row.iloc[0]),
                    "estimate": est, "reference": ref, "reference_carbide": float(g.reference_carbide.iloc[0]),
                    "range_pp": rng, "accepted": acc, "signed_error_pp": 100 * (est - ref), "error_pp": err,
                    "error_carbide_pp": 100 * abs(est - float(g.reference_carbide.iloc[0])),
                    "relative_error_pct": 100 * abs(est - ref) / ref if ref > 0 else np.nan,
                    "iou": float(g.iou.mean()), "iou_carbide": float(g.iou_carbide.mean()),
                    "wrong_accept": bool(acc and err > TOL_PP)})
    return pd.DataFrame(out)


def summarise(rows: pd.DataFrame, by) -> pd.DataFrame:
    out = []
    for key, g in rows.groupby(by, sort=True):
        acc = g[g.accepted]
        out.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "images": len(g),
                    "mean_error_pp": float(g.error_pp.mean()), "mean_signed_pp": float(g.signed_error_pp.mean()),
                    "mean_relative_pct": float(g.relative_error_pct.mean()), "mean_iou": float(g.iou.mean()),
                    "mean_error_carbide_pp": float(g.error_carbide_pp.mean()), "mean_iou_carbide": float(g.iou_carbide.mean()),
                    "accepted": int(g.accepted.sum()), "wrong_accepts": int(g.wrong_accept.sum()),
                    "largest_accepted_error_pp": float(acc.error_pp.max()) if len(acc) else np.nan,
                    "mean_error_accepted_pp": float(acc.error_pp.mean()) if len(acc) else np.nan})
    return pd.DataFrame(out)


def verdict(readers: pd.DataFrame) -> dict:
    """readers: summarise() of one set's three readers."""
    if len(readers) != 3:
        raise SystemExit(f"expected 3 readers, got {len(readers)}")
    mean_err, mean_iou = float(readers.mean_error_pp.mean()), float(readers.mean_iou.mean())
    wrong = [int(w) for w in readers.wrong_accepts]
    transfers = (mean_err <= READING["mean_error_at_most_pp"] and mean_iou >= READING["mean_iou_at_least"]
                 and max(wrong) <= READING["wrong_accepts_any_reader"])
    safe = sum(wrong) <= READING["fails_safely_at_most_wrong"]
    return {"verdict": "transfers" if transfers else ("fails safely" if safe else "fails"), "mean_error_pp": mean_err,
            "mean_iou": mean_iou, "wrong_accepts_per_reader": wrong, "wrong_accepts_total": sum(wrong),
            "error_ok": mean_err <= READING["mean_error_at_most_pp"], "iou_ok": mean_iou >= READING["mean_iou_at_least"]}


# ---------------------------------------------------------------- baselines and label noise


def baseline_summary(base: pd.DataFrame, means: pd.DataFrame, ref_img: pd.DataFrame) -> dict:
    """ref_img: one row per image with the reference (any model's image table)."""
    out = {}
    if base is not None and len(base):
        bi = image_table(base, ["method", "fold", "page_id", "row"])
        for method, g in bi.groupby("method"):
            per_fold = g.groupby("fold").agg(err=("error_pp", "mean"), iou=("iou", "mean"), signed=("signed_error_pp", "mean"))
            out[method] = {"per_fold_error_pp": per_fold.err.to_dict(), "mean_error_pp": float(per_fold.err.mean()),
                           "min_error_pp": float(per_fold.err.min()), "max_error_pp": float(per_fold.err.max()),
                           "mean_iou": float(per_fold.iou.mean()), "mean_signed_pp": float(per_fold.signed.mean())}
    if means is not None and len(means):
        refs = ref_img.drop_duplicates("page_id").set_index("page_id").reference
        per = {r.fold: float((100 * (r.training_fraction - refs).abs()).mean()) for r in means.itertuples()}
        out["training_mean"] = {"per_fold_error_pp": per, "mean_error_pp": float(np.mean(list(per.values()))),
                                "min_error_pp": min(per.values()), "max_error_pp": max(per.values()),
                                "training_fraction": {r.fold: float(r.training_fraction) for r in means.itertuples()}}
    return out


def label_noise(root: Path, reference: str) -> list[dict]:
    """Per image finished by the reference and another labeller: e19_labels' pair statistics on the saved PNGs."""
    import e19_labels as L

    plan = P.plan_inputs(root, reference, allow_partial=True)  # the same guard; reads labels only
    ref = plan["labellers"][plan["reference"]]["images"]
    rows = []
    for name, p in plan["labellers"].items():
        if name == plan["reference"]:
            continue
        for page_id in sorted(set(ref) & set(p["images"])):
            a, b = P._read_png_gray(root / ref[page_id]), P._read_png_gray(root / p["images"][page_id])
            fa, fb, iou = L._pair_stats(a, b, [1, 2])
            ca, cb, ciou = L._pair_stats(a, b, [1])
            rows.append({"page_id": page_id, "other": name, "reference_pct": fa, "other_pct": fb, "diff_pp": fa - fb,
                         "iou": iou, "carbide_only_diff_pp": ca - cb, "carbide_only_iou": ciou})
    return rows


# ---------------------------------------------------------------- main


def fmt(x, f="{:.2f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


def mean_range(vals, f="{:.2f}") -> str:
    v = [x for x in vals if not (isinstance(x, float) and np.isnan(x))]
    return "n/a" if not v else f"{f.format(np.mean(v))} ({f.format(min(v))}-{f.format(max(v))})"


def score(root: Path = ROOT, out: Path | None = None) -> dict:
    root = Path(root)
    out = Path(out) if out is not None else root / P.OUT_REL
    d = root / P.OUT_REL
    pred = pd.read_csv(d / "predictions.csv")
    base = pd.read_csv(d / "baselines.csv") if (d / "baselines.csv").exists() else None
    means = pd.read_csv(d / "training_mean.csv") if (d / "training_mean.csv").exists() else None
    prov = json.loads((d / "predict_provenance.json").read_text(encoding="utf-8"))
    P.verify_sha_log(root)  # the label files are still those the predictions were scored against
    reference = prov["reference_labeller"]
    sets = [s for s in P.SETS if s in set(pred["set"])]
    if "starter" not in sets:
        raise SystemExit("no starter-only predictions: the verdict cannot be computed")

    ref_pred = pred[pred.labeller == reference]
    crops = crop_table(ref_pred, IMAGE_KEYS)
    img = image_table(ref_pred, IMAGE_KEYS)
    readers = rule_rows(img, ["set", "fold", "page_id"], len(P.SEEDS))
    nine = rule_rows(img, ["set", "page_id"], len(P.SEEDS) * len(P.FOLDS))
    reader_sum = summarise(readers, ["set", "fold"])
    nine_sum = summarise(nine, ["set"])
    single = img.groupby(["set", "fold", "seed"]).agg(err=("error_pp", "mean"), iou=("iou", "mean")).reset_index()
    verdicts = {s: verdict(reader_sum[reader_sum["set"] == s]) for s in sets}
    base_sum = baseline_summary(base[base.labeller == reference] if base is not None else None, means,
                                img[img["set"] == "starter"])
    noise = label_noise(root, reference)
    vs_other = {}
    for name in sorted(set(pred.labeller) - {reference}):
        oi = image_table(pred[pred.labeller == name], IMAGE_KEYS)
        orr = summarise(rule_rows(oi, ["set", "fold", "page_id"], len(P.SEEDS)), ["set", "fold"])
        vs_other[name] = {s: verdict(orr[orr["set"] == s]) for s in sets if (orr["set"] == s).sum() == 3}

    out.mkdir(parents=True, exist_ok=True)
    crops.to_csv(out / "score_crops.csv", index=False)
    img.to_csv(out / "score_images.csv", index=False)
    readers.to_csv(out / "score_readers.csv", index=False)
    nine.to_csv(out / "score_nine.csv", index=False)
    numbers = {"reading": READING, "tau_pp": TAU_PP, "tolerance_pp": TOL_PP, "reference_labeller": reference,
               "images": sorted(img.page_id.unique()), "not_labelled": prov.get("not_labelled", []),
               "verdict_starter_only": verdicts["starter"], "verdicts_other_sets": {s: verdicts[s] for s in sets if s != "starter"},
               "readers": reader_sum.to_dict("records"), "nine_models": nine_sum.to_dict("records"),
               "single_models": single.to_dict("records"), "crop_mean_error_pp": crops.groupby("set").error_pp.mean().to_dict(),
               "baselines": base_sum, "label_noise": noise, "against_other_labellers": vs_other}
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float) + "\n", encoding="utf-8")

    v = verdicts["starter"]
    n_img = img.page_id.nunique()
    md = ["# E19: the frozen models on new metal (Guitar and Nayak, Zenodo 17952701 and 17722651)", "",
          f"Choices fixed before any image was chosen: `logs/e19_choices_before_run.md`. Reference labels: "
          f"{reference}; {n_img} images" + (f" (not labelled, not read: {', '.join(prov['not_labelled'])})" if prov.get("not_labelled") else "")
          + ". Only slow scans exist, so only accept or abstain is tested.", "",
          f"## Verdict (fixed reading, starter-only models): **{v['verdict']}**", "",
          "| Condition for \"transfers\" | Value | Holds |", "|---|---|---|",
          f"| Mean error over images, mean of the three readers, at most 5 pp | {v['mean_error_pp']:.2f} pp | {'yes' if v['error_ok'] else 'no'} |",
          f"| Mean IoU at least 0.6 | {v['mean_iou']:.3f} | {'yes' if v['iou_ok'] else 'no'} |",
          f"| No wrong accept by the three-trainings rule in any reader | {' / '.join(map(str, v['wrong_accepts_per_reader']))} "
          f"(of {n_img} per reader) | {'yes' if max(v['wrong_accepts_per_reader']) == 0 else 'no'} |", "",
          f"\"Fails safely\" = does not transfer, at most one wrong accept in all (here {v['wrong_accepts_total']}).", "",
          "## Every model set (mean over the three readers, range in brackets)", "",
          "| Set | Error, all images (pp) | Signed (pp) | Relative error (%) | IoU | Single model error (pp) | "
          "Accepted (three trainings) | Wrong accepts | Largest accepted error (pp) | Nine models: accepted, wrong | Reading |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sets:
        r = reader_sum[reader_sum["set"] == s]
        n9 = nine_sum[nine_sum["set"] == s].iloc[0]
        md.append(f"| {SET_NAME[s]} | {mean_range(r.mean_error_pp)} | {mean_range(r.mean_signed_pp, '{:+.2f}')} | "
                  f"{mean_range(r.mean_relative_pct, '{:.0f}')} | {mean_range(r.mean_iou, '{:.3f}')} | "
                  f"{mean_range(single[single['set'] == s].err)} | {' / '.join(str(x) for x in r.accepted)} of {n_img} | "
                  f"{' / '.join(str(x) for x in r.wrong_accepts)} | {mean_range(r.largest_accepted_error_pp)} | "
                  f"{int(n9.accepted)}, {int(n9.wrong_accepts)} | {verdicts[s]['verdict']}{'' if s == 'starter' else ' (descriptive)'} |")
    md += ["", "Readers are the three folds (trained without AsCast, Q980_0h_WC, Q980_9h_AC respectively). Without the "
           "shell in the reference (carbide only), mean error and IoU per set: " +
           "; ".join(f"{SET_NAME[s]} {reader_sum[reader_sum['set'] == s].mean_error_carbide_pp.mean():.2f} pp, "
                     f"{reader_sum[reader_sum['set'] == s].mean_iou_carbide.mean():.3f}" for s in sets) + ".", "",
           "## Comparisons (mean over the three folds, range in brackets)", "", "| Method | Error (pp) | IoU |", "|---|---|---|"]
    for m, b in base_sum.items():
        md.append(f"| {m.replace('_', ' ')} | {b['mean_error_pp']:.2f} ({b['min_error_pp']:.2f}-{b['max_error_pp']:.2f}) | "
                  f"{fmt(b.get('mean_iou'), '{:.3f}')} |")
    md += ["", "## Per image, starter-only readers (three-trainings rule)", "",
           "| Image | Row | Reference (%) | Reader estimates (%) | Ranges (pp) | Decisions | Errors (pp) |", "|---|---|---|---|---|---|---|"]
    sr = readers[readers["set"] == "starter"]
    for page_id, g in sr.groupby("page_id", sort=True):
        g = g.sort_values("fold")
        md.append(f"| {page_id} | {int(g.row.iloc[0])} | {100 * g.reference.iloc[0]:.2f} | "
                  f"{' / '.join(f'{100 * x:.2f}' for x in g.estimate)} | {' / '.join(f'{x:.2f}' for x in g.range_pp)} | "
                  f"{' / '.join('accept' if a else 'abstain' for a in g.accepted)} | "
                  f"{' / '.join(f'{x:+.2f}' for x in g.signed_error_pp)} |")
    md += ["", "Wrong accepts by name (three-trainings rule; nine-model rule):"]
    for s in sets:
        w = readers[(readers["set"] == s) & readers.wrong_accept]
        w9 = nine[(nine["set"] == s) & nine.wrong_accept]
        md.append(f"- {SET_NAME[s]}: " + ("; ".join(f"{r.page_id} by {r.fold} {r.signed_error_pp:+.2f} pp" for r in w.itertuples()) or "none")
                  + "; nine models: " + ("; ".join(f"{r.page_id} {r.signed_error_pp:+.2f} pp" for r in w9.itertuples()) or "none"))
    md += ["", f"Crop level (four 1024 crops per image, every model): mean error per set " +
           ", ".join(f"{SET_NAME[s]} {crops[crops['set'] == s].error_pp.mean():.2f} pp" for s in sets) + " (`score_crops.csv`)."]
    md += ["", "## Label noise", ""]
    if noise:
        md += ["| Image | Other labeller | Reference (%) | Other (%) | Difference (pp) | IoU | Carbide only: difference (pp), IoU |",
               "|---|---|---|---|---|---|---|"]
        for r in noise:
            md.append(f"| {r['page_id']} | {r['other']} | {r['reference_pct']:.2f} | {r['other_pct']:.2f} | {r['diff_pp']:+.2f} | "
                      f"{r['iou']:.3f} | {r['carbide_only_diff_pp']:+.2f}, {r['carbide_only_iou']:.3f} |")
        for name, vs in vs_other.items():
            md.append("")
            md.append(f"Against {name}'s labels instead: " + "; ".join(f"{SET_NAME[s]} {x['mean_error_pp']:.2f} pp, IoU "
                                                                     f"{x['mean_iou']:.3f}, {x['verdict']}" for s, x in vs.items()) + ".")
    else:
        md.append("One labeller only: no label noise measured.")
    md += ["", "Files: `score_crops.csv`, `score_images.csv` (every model and image), `score_readers.csv`, `score_nine.csv`, "
           "`numbers.json`.", "", "---",
           f"Written {dt.datetime.now().astimezone().isoformat(timespec='seconds')} by `scripts/e19_score.py`."]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return numbers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.parse_args(argv)
    n = score(ROOT)
    sys.stdout.reconfigure(errors="replace")
    print((ROOT / P.OUT_REL / "summary.md").read_text(encoding="utf-8"))
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
