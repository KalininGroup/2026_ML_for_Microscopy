"""Gates for an agent track's logbook: did every try follow the method? Prints problems, exits 1 if any.

    python scripts/check_track.py --track B2 [--results-dir results/split_v2]

Checks (Nick's "unlazy" list): tries within budget and numbered 1..n; every run had a hypothesis card;
every scored run has a verdict; cited runs have checked citations; every failed try says why; LLM usage
is logged with a model choice. Then prints the per-try numbers the report table needs.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from mh3._deps import read_rows  # noqa: E402

TRIES = 4  # team decision, 17 Dec


def check_rows(rows, tries=TRIES):
    problems = []
    if len(rows) > tries:
        problems.append(f"{len(rows)} tries logged, budget is {tries}")
    if [r.get("try") for r in rows] != list(range(1, len(rows) + 1)):
        problems.append(f"try numbers are {[r.get('try') for r in rows]}, expected 1..{len(rows)}")
    for r in rows:
        t = f"try {r.get('try')}"
        if r.get("status") == "ok":
            if not r.get("card"):
                problems.append(f"{t}: ran without a hypothesis card")
            if not (r.get("verdict") or {}).get("verdict"):
                problems.append(f"{t}: scored but has no verdict")
        elif not r.get("decision_reason"):
            problems.append(f"{t}: failed without a reason")
        if r.get("sources") not in (None, [], ["own reasoning"]) and not r.get("citations"):
            problems.append(f"{t}: cites {r['sources']} but no checked citations")
        if any((c or {}).get("verdict") == "critic_failed" for c in r.get("critique") or []):
            problems.append(f"{t}: the reviewer call failed, so the run had no method review")
        llm = r.get("llm") or {}
        if not llm.get("calls"):
            problems.append(f"{t}: no LLM calls logged")
        if not r.get("model_choices"):
            problems.append(f"{t}: no model choice logged")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, choices=["B2", "B3"])
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--tries", type=int, default=TRIES)
    a = ap.parse_args()
    rows = read_rows(a.track, a.results_dir)
    for r in rows:
        v, llm = r.get("val") or {}, r.get("llm") or {}
        print(f"try {r.get('try')}: {r.get('status'):6} {r.get('decision'):7} change={r.get('change')} "
              f"iou={v.get('iou_martensite')} frac_mae_pp={v.get('frac_mae_pp')} "
              f"verdict={(r.get('verdict') or {}).get('verdict')} gpu_s={r.get('gpu_seconds')} "
              f"llm_calls={llm.get('calls')} tokens={llm.get('tokens_in')}/{llm.get('tokens_out')} "
              f"usd={llm.get('cost_usd')} models={llm.get('models')}")
    problems = check_rows(rows, a.tries)
    print("\n".join(["", "PROBLEMS:", *problems]) if problems else f"\n{a.track}: all gates pass ({len(rows)} tries)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
