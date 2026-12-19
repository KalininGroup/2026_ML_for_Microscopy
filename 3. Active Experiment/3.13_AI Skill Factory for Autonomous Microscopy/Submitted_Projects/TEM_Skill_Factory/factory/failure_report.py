"""Failure report: sort the saved runs so the weak spots show up first (no twin, no LLM, reads files only).

    python factory/failure_report.py                       # newest version of every task
    python factory/failure_report.py --task eucentric_height --all-versions

Reads generated_skills/_attempts/logs/<task>_v<n>_seed<s>.json (one file per skill version and seed,
written by the factory). For each run it shows the start state, pass/fail, the end result, the time, and
"limit %" = how close the end result came to the pass line (100 % = exactly on the line; above = fail). Flags:
  FAIL   did not pass                     CLOSE  passed, but above 70 % of the limit (fragile on unseen seeds)
  SLOW   slower than 120 s                CRASH  the skill raised an error
The worst runs come first: read their printouts (the file named in the last column) to learn WHY.
Note: a new factory run reuses the names v1, v2, ...; older runs survive only in git.
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / "generated_skills" / "_attempts" / "logs"
NAME = re.compile(r"^(?P<task>.+)_v(?P<v>\d+)_seed(?P<seed>\d+)\.json$")


def judge(task, check):
    """(end result as text, limit fraction: < 1 passes) from the bench's check details."""
    c = check or {}
    try:
        if task == "eucentric_height":
            return f"end {c['end_um']:+.3f} µm", abs(c["end_um"]) / 0.5
        if task == "tem_autofocus":
            return f"defocus {c['defocus_nm']:+.1f} nm", abs(c["defocus_nm"]) / 50.0
        if task == "center_c2_aperture":
            return f"misalign. {c['end']:.4f}", c["end"] / 0.01
        if task == "find_particles":
            return f"F1 {c['f1']:.2f} ({c['matched']}/{c['true']} found, {c['found']} given)", 0.6 / max(c["f1"], 1e-9)
        if task == "raster_count":
            return f"count {c['count']} vs {c['true']}", c["relative_error"] / 0.15
    except (KeyError, TypeError):
        pass
    return "no result", float("inf")


def start_text(task, r):
    c, s = r.get("check") or {}, r.get("start_truth") or {}
    if task == "eucentric_height" and "start_um" in c:
        return f"height error {c['start_um']:+.2f} µm"
    if task == "center_c2_aperture" and "start" in c:
        return f"misalign. {c['start']:.3f} (= {c['start'] * 20:.1f} µm)"
    if task == "tem_autofocus" and s.get("defocus_nm") is not None:
        return f"defocus {s['defocus_nm']:+.0f} nm"
    if r.get("params"):
        return json.dumps(r["params"])
    return "(start not recorded)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    ap.add_argument("--all-versions", action="store_true", help="every skill version, not only the newest")
    a = ap.parse_args()
    runs = defaultdict(list)                       # (task, version) -> runs
    for f in sorted(LOGS.glob("*.json")):
        mt = NAME.match(f.name)
        if not mt or (a.task and mt["task"] != a.task):
            continue
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        r["_file"], r["_seed"], r["_time"] = f.name, int(mt["seed"]), f.stat().st_mtime
        runs[(mt["task"], int(mt["v"]))].append(r)
    if not runs:
        print(f"no logs in {LOGS}")
        return
    newest = {}                                    # per task: the version whose files were written last
    for (task, v), rs in runs.items():             # (a new factory run starts again at v1, so not max(v))
        t = max(r["_time"] for r in rs)
        if task not in newest or t > newest[task][1]:
            newest[task] = (v, t)
    newest = {k: v for k, (v, _) in newest.items()}
    for (task, v) in sorted(runs):
        if not a.all_versions and v != newest[task]:
            continue
        rows = []
        for r in runs[(task, v)]:
            end, frac = judge(task, r.get("check"))
            flags = []
            if r.get("error"):
                flags.append("CRASH")
            if not r.get("ok"):
                flags.append("FAIL")
            elif frac > 0.7:
                flags.append("CLOSE")
            if (r.get("seconds") or 0) > 120:
                flags.append("SLOW")
            rows.append((frac, r, end, flags))
        rows.sort(key=lambda t: -t[0])
        n, ok = len(rows), sum(1 for _, r, _, _ in rows if r.get("ok"))
        secs = [r.get("seconds") or 0 for _, r, _, _ in rows]
        when = datetime.fromtimestamp(max(r["_time"] for _, r, _, _ in rows)).strftime("%Y-%m-%d %H:%M")
        label = f"v{v}"
        print(f"\n=== {task} {label}: {ok}/{n} passed, mean {sum(secs)/n:.0f} s, score on these seeds "
              f"{(ok / n) / (1 + sum(secs) / n / 300):.2f}   (last run {when})")
        print(f"   {'seed':>5}  {'start':<34} {'end':<40} {'limit %':>8} {'time':>6}  flags / printout")
        for frac, r, end, flags in rows:
            pct = "inf" if frac == float("inf") else f"{100 * frac:.0f}"
            print(f"   {r['_seed']:>5}  {start_text(task, r):<34} {end:<40} {pct:>8} {r.get('seconds') or 0:>5.0f}s  "
                  f"{' '.join(flags) or 'ok'}  {r['_file'] if flags else ''}")
            if r.get("error"):
                print(f"          error: {r['error'].strip().splitlines()[-1][:150]}")


if __name__ == "__main__":
    main()
