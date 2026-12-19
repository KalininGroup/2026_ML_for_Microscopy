"""Builds results/ladder.json from saved files only (standard library, no data, no model run):
   development rungs  <- results/ladder_rows.csv.gz   (made by ladder/ladder.py, development rows 0-69)
   final rows         <- final/result_locked.json     (the one locked run; mean curve and cubic spline were never scored on these rows)
Run:  python3 ladder/collect_ladder.py"""
import csv, gzip, json, pathlib, statistics
ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNGS = ["mean curve", "mean + lines", "straight lines", "cubic spline", "learned, even points", "learned, chosen points"]
R = {}
with gzip.open(ROOT / "results/ladder_rows.csv.gz", "rt") as fh:
    for row in csv.DictReader(fh):
        R.setdefault((int(row["points"]), row["rung"]), []).append(float(row["rmse"]))
r3 = lambda x: round(x, 3)
dev = {}
for m in (8, 15, 38):
    d = {n: r3(statistics.median(R[m, n])) for n in RUNGS}; assert all(len(R[m, n]) == 7000 for n in RUNGS)
    lines, even, chosen = d["straight lines"], d["learned, even points"], d["learned, chosen points"]
    d["from_learning_pp"] = r3(lines - even); d["from_point_choice_pp"] = r3(even - chosen); d["total_pp"] = r3(lines - chosen)
    d["learning_share_pct"] = round(100 * (lines - even) / (lines - chosen), 1); d["point_choice_share_pct"] = round(100 * (even - chosen) / (lines - chosen), 1)
    d["learning_factor"] = round(lines / even, 2); d["point_choice_factor"] = round(even / chosen, 2); dev[str(m)] = d
L = json.loads((ROOT / "final/result_locked.json").read_text())
fin = {}
for m in (8, 15, 38):
    g = lambda k: r3(L[f"Forward|{m}|{k}"]["rmse"][0])
    f = dict(straight_lines=g("linear"), one_gaussian_even_points=g("gauss-u"), other_model_kernel_ridge_even_points=g("b/b_even"), final_method_chosen_points=g("a/a1"),
             one_gaussian_chosen_points=g("gauss-qr"))
    f["from_learning_pp"] = r3(f["straight_lines"] - f["other_model_kernel_ridge_even_points"]); f["from_point_choice_pp"] = r3(f["other_model_kernel_ridge_even_points"] - f["final_method_chosen_points"])
    f["learning_share_pct"] = round(100 * f["from_learning_pp"] / (f["straight_lines"] - f["final_method_chosen_points"]), 1)
    fin[str(m)] = f
out = dict(development=dev, final=fin,
           note="Median curve error, % of each curve's range, Forward scan. development = rows 0-69, 7 tests of 10 rows, same curves for every rung; learned = the final model a/a.py with even or chosen points. "
                "final = rows 75-99, scored once: only straight lines, other learned versions and the final method exist there. The 'even points' rung of the final model itself was never scored on rows 75-99, "
                "so its closest saved stand-in is the other model b/b_even (kernel ridge, even points). Mean curve and cubic spline were never scored on rows 75-99 and are not recomputed (locked). "
                "learning = even points, learned model against straight lines; point choice = chosen against even points, same learned model. Development numbers carry the selection optimism of about 60 variants compared on those rows.")
(ROOT / "results/ladder.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))
