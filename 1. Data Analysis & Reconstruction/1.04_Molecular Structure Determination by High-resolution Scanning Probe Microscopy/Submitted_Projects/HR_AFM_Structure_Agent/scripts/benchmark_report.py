"""Summarise evaluation CSVs and compare run_eval.py summary JSONs.

Examples (from repository root):
  python scripts/benchmark_report.py --molecules results/batch/DATE/results.csv
  python scripts/benchmark_report.py --tip results/tip_judge_all/baseline.csv
  python scripts/benchmark_report.py --eval-dir results/eval

The eval comparison scans results/eval/*/summary.json. Name run folders chance,
M1, M1b, or M1c (or use predictor name shuffle for chance) for the slide table.
No API calls are made. Uses only Python's standard library.
"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def metric(values):
    k, n = sum(values), len(values)
    return {"correct": k, "n": n, "accuracy": k / n if n else None,
            "wilson_95": wilson(k, n)}


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_bool(value):
    value = (value or "").strip().lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    return None


def molecule_report(path):
    rows = read_rows(path)
    if not rows or not {"folder", "correct_top1", "correct_top3"} <= set(rows[0]):
        raise ValueError(f"{path} must be run_batch.py results.csv with folder/correct_top1/correct_top3 columns")
    total = {"top1": [], "top3": []}
    groups = defaultdict(lambda: {"top1": [], "top3": []})
    for row in rows:
        folder = row["folder"] or "(unspecified)"
        for rank in ("top1", "top3"):
            value = parse_bool(row.get("correct_" + rank))
            if value is not None:
                total[rank].append(value)
                groups[folder][rank].append(value)
    return {"source": str(path), "overall": {k: metric(v) for k, v in total.items()},
            "by_reference": {name: {k: metric(v) for k, v in scores.items()}
                             for name, scores in sorted(groups.items())}}


def tip_report(path, expected):
    rows = read_rows(path)
    if not rows or not {"label", "baseline"} <= set(rows[0]):
        raise ValueError(f"{path} must be eval_tip_judge.py baseline.csv with label/baseline columns")
    scored = [r for r in rows if r.get("label", "").strip() and r.get("baseline", "").strip()]
    values = [r["label"].strip().casefold() == r["baseline"].strip().casefold() for r in scored]
    return {"source": str(path), "accuracy": metric(values), "expected_n": expected or None,
            "expected_n_match": None if not expected else len(values) == expected,
            "unscored_rows": len(rows) - len(scored)}


def variant_name(run_name):
    key = run_name.casefold()
    if re.match(r"^(chance|shuffle)(?:$|[-_])", key):
        return "Chance"
    if re.match(r"^m1b(?:$|[-_])", key):
        return "M1b"
    if re.match(r"^m1c(?:$|[-_])", key):
        return "M1c"
    if re.match(r"^m1(?:$|[-_])", key):
        return "M1"
    return run_name


def eval_summaries(root):
    """Read all direct results/eval/<run>/summary.json files without merging runs."""
    results = []
    for path in sorted(Path(root).glob("*/summary.json")):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read {path}: {exc}") from exc
        if not isinstance(summary, dict):
            raise ValueError(f"{path} must contain an object keyed by reference kind")
        results.append({"run": path.parent.name, "variant": variant_name(path.parent.name),
                        "path": str(path),
                        "exact": summary.get("exact"), "expert": summary.get("expert")})
    return results


def pct(value):
    return "-" if value is None else f"{100 * value:.1f}%"


def eval_cell(run, kind):
    scores = run.get(kind)
    if not isinstance(scores, dict):
        return "-"
    n, answered = scores.get("n"), scores.get("answered")
    top1, top3 = scores.get("top1"), scores.get("top3")
    ci = scores.get("top1_CI95")
    ci_text = f" [{pct(ci[0])}-{pct(ci[1])}]" if isinstance(ci, list) and len(ci) == 2 else ""
    coverage = f"; {answered}/{n} answered" if n is not None and answered is not None else ""
    return f"top-1 {pct(top1)}{ci_text}; top-3 {pct(top3)}{coverage}"


def comparison_table(runs):
    columns = ["Model / run", "Exact references", "Expert carbon-core references", "Cost (USD)"]
    rows = ["| " + " | ".join(columns) + " |", "|---|---|---|---:|"]
    expected = {"Chance": 0, "M1": 1, "M1b": 2, "M1c": 3}
    present = {run["variant"] for run in runs}
    for variant in expected:
        if variant not in present:
            runs.append({"run": variant, "variant": variant, "exact": None, "expert": None})
    runs = sorted(runs, key=lambda x: (expected.get(x["variant"], 4), x["run"].casefold()))
    for run in runs:
        costs = [run[k].get("cost_usd") for k in ("exact", "expert") if isinstance(run.get(k), dict)
                 and run[k].get("cost_usd") is not None]
        cost = f"${sum(costs):.4f}" if costs else "-"
        label = run["variant"] if run["run"].casefold() == run["variant"].casefold() else f"{run['variant']} ({run['run']})"
        rows.append("| " + " | ".join((label, eval_cell(run, "exact"), eval_cell(run, "expert"), cost)) + " |")
    return "\n".join(rows)


def show(name, m):
    ci = m["wilson_95"]
    interval = "n/a" if ci is None else pct(ci[0]) + " to " + pct(ci[1])
    return f"{name}: {m['correct']}/{m['n']} = {pct(m['accuracy'])} (95% CI {interval})"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecules", help="run_batch.py results.csv")
    ap.add_argument("--tip", help="eval_tip_judge.py baseline.csv")
    ap.add_argument("--eval-dir", default="results/eval", help="scan for */summary.json")
    ap.add_argument("--expected-tip-n", type=int, default=445,
                    help="expected Zahl-labelled cases (default 445; 0 disables count check)")
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()
    if a.expected_tip_n < 0:
        ap.error("--expected-tip-n must be non-negative")
    result = {"interval": "Wilson 95%", "molecules": None, "tip_labels": None, "eval_runs": []}
    if a.molecules:
        result["molecules"] = molecule_report(a.molecules)
    if a.tip:
        result["tip_labels"] = tip_report(a.tip, a.expected_tip_n)
    result["eval_runs"] = eval_summaries(a.eval_dir)
    if not a.molecules and not a.tip and not result["eval_runs"]:
        ap.error(f"no CSV inputs or evaluation summaries found under {a.eval_dir}")

    lines = ["Benchmark summary (Wilson 95% confidence intervals)"]
    mol = result["molecules"]
    if mol:
        lines += ["", "Known molecule blind test (per evaluated image):"]
        lines += ["  " + show(k, mol["overall"][k]) for k in ("top1", "top3")]
        for name, scores in mol["by_reference"].items():
            lines.append(f"  {name}: top1 {scores['top1']['correct']}/{scores['top1']['n']}; "
                         f"top3 {scores['top3']['correct']}/{scores['top3']['n']}")
    tip = result["tip_labels"]
    if tip:
        lines += ["", "Zahl tip-label benchmark:", "  " + show("accuracy", tip["accuracy"])]
        if tip["expected_n"]:
            lines.append(f"  expected labels {tip['expected_n']}; scored {tip['accuracy']['n']}; "
                         f"count matches: {tip['expected_n_match']}")
        if tip["unscored_rows"]:
            lines.append(f"  unscored rows: {tip['unscored_rows']}")
    if result["eval_runs"]:
        lines += ["", "Evaluation comparison (from results/eval/*/summary.json):", comparison_table(result["eval_runs"])]
    else:
        lines += ["", f"No evaluation summary files found under {a.eval_dir}."]
    lines += ["", "Molecule intervals are per row; multiple images of one reference may be correlated."]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out / 'benchmark.json'} and {out / 'summary.txt'}")


if __name__ == "__main__":
    main()
