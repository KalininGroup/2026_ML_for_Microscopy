"""Benchmark a module over many cases.

    uv run python -m microscopy.harness --module measure                    # offline synthetic scenes (default)
    uv run python -m microscopy.harness --module all --source fixtures      # recorded sandbox fixtures
    uv run python -m microscopy.harness --module align --source live --specimens asic --seeds 1 2   # YOUR sandbox, sequential
    uv run python -m microscopy.harness --module all --mode agent           # Claude agent instead of the scripted pipeline
    uv run python -m microscopy.harness --compare runs/A runs/B            # diff two runs for a PR

Holdout seeds (seed % 5 == 0) are skipped unless --include-holdout. Writes runs/harness-<ts>/results.jsonl,
summary.json and summary.md. Compare before/after in your PR.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from microscopy import challenges, config
from microscopy.harness.cases import build_cases
from microscopy.harness.metrics import summarize
from microscopy.harness.runner import MODULES, run_case

SHOW = {
    "align": ("focus_err_m", "stig_err", "final_sharpness", "gun_pct", "wobble_px", "est_live_s", "writes",
              "dose_C", "touch_alarms"),
    "locate": ("pos_err_m", "est_live_s", "writes", "dose_C", "touch_alarms"),
    "measure": ("abs_rel_err", "est_live_s", "writes", "dose_C"),
    "all": ("abs_rel_err", "pos_err_m", "est_live_s", "writes", "dose_C", "touch_alarms"),
}


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def pct(v, sign: bool = True) -> str:
    """Fraction as a percent ('+12.3 %'), or '-' if missing/non-finite."""
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return "-"
    return f"{100 * v:+.1f} %" if sign else f"{100 * v:.0f} %"


def _delta(a, b) -> str:
    """Signed delta between two floats, or '-' if either is missing/non-finite."""
    if a is None or b is None:
        return "-"
    if isinstance(a, float) and isinstance(b, float) and math.isfinite(a) and math.isfinite(b):
        return f"{b - a:+.3g}"
    return "-"


def summary_md(summary: dict, args) -> str:
    lines = [f"# Harness {args.module} ({args.source}, {args.mode})", ""]
    for mod, e in summary["modules"].items():
        cols = SHOW.get(mod, ())
        lines.append(f"## {mod}: {e['n']} cases, {e['errors']} errors")
        lines.append("")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        lines.append("| " + " | ".join(fmt(e["mean"].get(c)) for c in cols) + " |")
        if "pass_rate" in e:
            lines.append("")
            lines.append(f"pass rate {fmt(e['pass_rate'])}, expected total score over the 16 challenges "
                         f"**{e['expected_total_score']:.0f}** (max 16000)")
            cal = e["calibration"]
            if cal.get("n"):
                lines.append(f"calibration: n={cal['n']} brier={cal['brier']:.3f} accuracy={cal['accuracy']:.2f} "
                             f"mean confidence={cal['mean_conf']:.2f}")
            # Per-challenge breakdown: tells you which of the 16 are passing, not just the aggregate
            per_ch = e.get("expected_score_per_challenge", {})
            signed = e.get("signed_error_per_challenge", {})
            if per_ch:
                lines.append("")
                lines.append("### Per-challenge expected scores and signed error")
                lines.append("")
                lines.append("Signed error = (measured - true) / true. n counts cases with a known true value.")
                lines.append("")
                lines.append("| challenge | expected score | n | mean signed error | min | max | tolerance |")
                lines.append("|---|---|---|---|---|---|---|")
                for cid, s in sorted(per_ch.items()):
                    se = signed.get(cid, {})
                    lines.append(f"| {cid} | {fmt(s)} | {se.get('n', 0)} | {pct(se.get('mean'))} | {pct(se.get('min'))} "
                                 f"| {pct(se.get('max'))} | {pct(challenges.spec(cid).tolerance, sign=False)} |")
        lines.append("")
    return "\n".join(lines)


def compare_md(dir_a: Path, dir_b: Path) -> str:
    """Diff two summary.json files into a markdown table for PR review."""
    a = json.loads((dir_a / "summary.json").read_text())
    b = json.loads((dir_b / "summary.json").read_text())
    lines = ["# Harness comparison", "",
             f"**Before:** `{dir_a.name}`  ", f"**After:** `{dir_b.name}`", ""]
    for mod in sorted(set(a["modules"]) | set(b["modules"])):
        ea, eb = a["modules"].get(mod, {}), b["modules"].get(mod, {})
        lines.append(f"## {mod} ({ea.get('n', 0)} → {eb.get('n', 0)} cases)")
        lines.append("")
        ma, mb = ea.get("mean", {}), eb.get("mean", {})
        lines.append("| metric | before | after | delta |")
        lines.append("|---|---|---|---|")
        for c in SHOW.get(mod, ()):
            va, vb = ma.get(c), mb.get(c)
            lines.append(f"| {c} | {fmt(va)} | {fmt(vb)} | {_delta(va, vb)} |")
        if "pass_rate" in ea or "pass_rate" in eb:
            pa, pb = ea.get("pass_rate"), eb.get("pass_rate")
            sa, sb = ea.get("expected_total_score"), eb.get("expected_total_score")
            lines.append(f"| pass_rate | {fmt(pa)} | {fmt(pb)} | {_delta(pa, pb)} |")
            lines.append(f"| expected_total_score | {fmt(sa)} | {fmt(sb)} | {_delta(sa, sb)} |")
            pca = ea.get("expected_score_per_challenge", {})
            pcb = eb.get("expected_score_per_challenge", {})
            all_cids = sorted(set(pca) | set(pcb))
            if all_cids:
                lines.append("")
                lines.append("### Per-challenge delta")
                lines.append("")
                lines.append("| challenge | before | after | delta |")
                lines.append("|---|---|---|---|")
                for cid in all_cids:
                    va, vb = pca.get(cid), pcb.get(cid)
                    lines.append(f"| {cid} | {fmt(va)} | {fmt(vb)} | {_delta(va, vb)} |")
            sea = ea.get("signed_error_per_challenge", {})
            seb = eb.get("signed_error_per_challenge", {})
            if sea or seb:
                lines.append("")
                lines.append("### Per-challenge mean signed error, (measured - true) / true")
                lines.append("")
                lines.append("| challenge | before | after |")
                lines.append("|---|---|---|")
                for cid in sorted(set(sea) | set(seb)):
                    lines.append(f"| {cid} | {pct(sea.get(cid, {}).get('mean'))} | {pct(seb.get(cid, {}).get('mean'))} |")
        lines.append("")
    return "\n".join(lines)


def _run_parallel(cases, module, out_dir, mode, images, workers) -> list[dict]:
    """Run cases in parallel with ProcessPoolExecutor. Prints progress as each finishes.

    Only safe for offline sources (fake/fixtures): each case is independent and writes
    to its own subdirectory. Never call this for --source live.
    """
    rows: list[dict | None] = [None] * len(cases)
    total = len(cases)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_case, case, module, out_dir, mode, images): i
                   for i, case in enumerate(cases)}
        for future in as_completed(futures):
            i = futures[future]
            row = future.result()
            rows[i] = row
            done += 1
            status = row["error"] or "  ".join(f"{k}={fmt(row.get(k))}" for k in SHOW[module][:3])
            print(f"[{done}/{total}] {row['case']}: {status}")
    return rows  # type: ignore[return-value]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m microscopy.harness")
    p.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"),
                   help="diff two run directories and print a comparison table; no benchmark is run")
    p.add_argument("--module", choices=MODULES, default="all")
    p.add_argument("--source", choices=("fake", "fixtures", "live"), default="fake")
    p.add_argument("--mode", choices=("scripted", "agent"), default="scripted")
    p.add_argument("--specimens", nargs="+", choices=challenges.CHALLENGE_SPECIMENS)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--challenges", nargs="+", choices=challenges.challenge_ids())
    p.add_argument("--include-holdout", action="store_true", help="final evaluation only: don't tune on these")
    p.add_argument("--images", action="store_true", help="save frames in per-case traces (slower, bigger)")
    p.add_argument("--fixtures-root", type=Path, help="default fixtures/ (full set); fixtures/mini = committed small set")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel workers for offline runs (default: CPU count; always 1 for --source live)")
    p.add_argument("--out")
    a = p.parse_args(argv)

    # --compare: diff two existing run directories and exit — no benchmark is run
    if a.compare:
        dir_a, dir_b = Path(a.compare[0]), Path(a.compare[1])
        for d in (dir_a, dir_b):
            if not (d / "summary.json").exists():
                print(f"error: {d}/summary.json not found", file=sys.stderr)
                return 1
        md = compare_md(dir_a, dir_b)
        print(md)
        out_path = dir_b / "compare.md"
        out_path.write_text(md)
        print(f"\nSaved to {out_path}", file=sys.stderr)
        return 0

    cases, skipped = build_cases(a.source, a.specimens, a.seeds, a.challenges, a.include_holdout, a.fixtures_root)
    if skipped:
        print(f"skipping holdout seeds {skipped} (use --include-holdout for the final evaluation)")
    if not cases:
        print("no cases (fixtures missing? run scripts/fetch_fixtures.py)")
        return 1

    out = config.RUNS_DIR / (a.out or f"harness-{time.strftime('%Y%m%d-%H%M%S')}-{a.module}-{a.source}")
    out.mkdir(parents=True, exist_ok=True)

    # Live runs must stay sequential: one sandbox per person, connect() closes the previous one.
    # Offline runs (fake/fixtures) are independent per case and safe to parallelise.
    workers = 1 if a.source == "live" else (a.workers or os.cpu_count() or 1)
    print(f"{len(cases)} cases -> {out} (workers={workers})")

    if workers > 1:
        rows = _run_parallel(cases, a.module, out, a.mode, a.images, workers)
    else:
        rows = []
        for i, case in enumerate(cases, 1):
            row = run_case(case, a.module, out, a.mode, a.images)
            rows.append(row)
            status = row["error"] or "  ".join(f"{k}={fmt(row.get(k))}" for k in SHOW[a.module][:3])
            print(f"[{i}/{len(cases)}] {case.name}: {status}")

    with (out / "results.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")

    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    md = summary_md(summary, a)
    (out / "summary.md").write_text(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
