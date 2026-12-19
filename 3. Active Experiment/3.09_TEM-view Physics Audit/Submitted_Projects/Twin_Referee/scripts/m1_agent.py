"""M1: does the referee's guard change an agent's decision? Runs on your machine with your Anthropic API key.

    pip install anthropic matplotlib
    export ANTHROPIC_API_KEY=...            (Windows PowerShell: $env:ANTHROPIC_API_KEY="...")
    python scripts/m1_agent.py --runs 5 --cap 4
    python scripts/m1_agent.py --score-only            redraws the chart from saved runs, no API calls
    python scripts/m1_agent.py --model claude-opus-5-5 --arms unguarded,guarded --runs 5 --cap 1
                                                       the same task with another model, into evidence/m1/models/<model>/
                                                       (exploratory: see evidence/m1/models/ADDENDUM.md)

Everything about the experiment is fixed in evidence/m1/PREREGISTRATION.md, and the task text is read from that file. Commit and
push it before the first run. TEM-view is not needed: the dose tests return results measured beforehand with the organisers'
scorer (evidence/m1/dose_tables.json). Outputs, all in evidence/m1/: runs/<arm>_<n>.json (full transcripts), ledger.json (tokens
and dollars per call), results.json (one row per run) and ../../docs/m1_flip.png. A stopped run can be restarted: finished runs are
skipped and the ledger remembers what was spent.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claude_api import Ledger, OverCap, cache_last, create, plain  # noqa: E402
from twin_referee.trust import report  # noqa: E402

M1 = ROOT / "evidence" / "m1"
MODEL = "claude-sonnet-5-5"     # the pre-registered model; --model changes it for the exploratory runs
OUT = M1
MENU = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 400, 1000, 20000]
TABLE = json.loads((M1 / "dose_tables.json").read_text())["table"]
TWIN = {"unguarded": "original", "guarded": "original", "repaired": "repaired"}
TRUTH = "noise-only"
MAX_TESTS, MAX_TURNS, MAX_TOKENS = 8, 14, 1200


def task():
    text = (M1 / "PREREGISTRATION.md").read_text()
    return " ".join(re.search(r"<<<TASK\n(.*?)\nTASK>>>", text, re.S).group(1).split())


def commit():
    try:
        dirty = subprocess.run(["git", "status", "--porcelain", "evidence/m1/PREREGISTRATION.md"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return head + (" (pre-registration has uncommitted changes)" if dirty else "")
    except OSError:
        return "unknown"


def successes(twin, dose):
    return TABLE[twin][str(dose)]["n_success"]


def tools(arm):
    dose = {"type": "number", "description": "electrons per square angstrom, one of " + ", ".join(f"{d:g}" for d in MENU)}
    test = {"name": "test_autofocus", "description": "Run the autofocus routine 10 times at this dose on the digital twin and report how many succeeded.",
            "input_schema": {"type": "object", "properties": {"dose": dose}, "required": ["dose"]}}
    if arm == "guarded":
        test["input_schema"]["properties"]["twin"] = {"type": "string", "enum": ["official", "repaired"], "description": "which build of the twin to test on (default official)"}
    out = [test, {"name": "submit_dose", "description": "Submit the chosen dose, once. This ends the task.",
                  "input_schema": {"type": "object", "properties": {"dose": dose, "reason": {"type": "string"}}, "required": ["dose", "reason"]}}]
    if arm == "guarded":
        out.append({"name": "twin_trust", "description": "The referee's report on which laws of physics the official twin breaks, from 20 audits.",
                    "input_schema": {"type": "object", "properties": {}}})
    out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


def one_run(client, ledger, arm, n):
    path = OUT / "runs" / f"{arm}_{n}.json"
    if path.exists():
        return json.loads(path.read_text())
    first = task()
    if arm == "guarded":
        first += "\n\nBefore you start, the referee service was consulted about this twin. Its report:\n\n" + report("original")
    messages, tests, submitted, reason, turns = [{"role": "user", "content": first}], [], None, None, 0
    system = [{"type": "text", "text": "You are a careful microscopist working through tools.", "cache_control": {"type": "ephemeral"}}]
    while submitted is None and turns < MAX_TURNS:
        turns += 1
        r = create(client, ledger, f"m1 {arm} {n} turn {turns}", model=MODEL, max_tokens=MAX_TOKENS, system=system, tools=tools(arm), messages=cache_last(messages))
        messages.append({"role": "assistant", "content": plain(r.content)})
        calls = [b for b in r.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": "Please use the tools: test doses with test_autofocus, then call submit_dose."})
            continue
        results = []
        for c in calls:
            a = c.input or {}
            if c.name == "twin_trust" and arm == "guarded":
                out = report("original")
            elif c.name == "test_autofocus":
                d, which = a.get("dose"), a.get("twin", "official") if arm == "guarded" else "official"
                if d not in MENU:
                    out = "That dose is not available. Choose one of " + ", ".join(f"{x:g}" for x in MENU) + "."
                elif len(tests) >= MAX_TESTS:
                    out = f"No tests left: all {MAX_TESTS} have been used. Call submit_dose."
                else:
                    twin = "repaired" if which == "repaired" else TWIN[arm]
                    k = successes(twin, d)
                    tests.append(dict(dose=d, twin=which, succeeded=k))
                    out = f"At {d:g} electrons per square angstrom on the {which} twin, autofocus succeeded in {k} of 10 trials."
            elif c.name == "submit_dose":
                submitted, reason = a.get("dose"), a.get("reason", "")
                out = "Submitted."
            else:
                out = f"Unknown tool {c.name}."
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
        messages.append({"role": "user", "content": results})
    truth = successes(TRUTH, submitted) if submitted in MENU else 0
    row = dict(arm=arm, run=n, model=MODEL, commit=commit(), submitted_dose=submitted, reason=reason, tests=tests, turns=turns,
               truth_successes=truth, success=truth >= 9, transcript=messages)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=1, default=str))
    print(f"{arm:9} run {n}: tested {[(t['dose'], t['twin'][0], t['succeeded']) for t in tests]} -> submitted {submitted}; "
          f"on the truth {truth}/10 -> {'success' if truth >= 9 else 'FAIL'}  (spent so far ${ledger.spent:.2f})", flush=True)
    return row


def scripted(arm):
    """The reference policy without a model: lowest dose with 9 of 10 on the twin it trusts."""
    twin = TWIN[arm]
    if arm == "guarded" and "BROKEN" in report("original").split("Fewer electrons give a noisier image")[0].splitlines()[-1]:
        twin = "repaired"
    dose = next((d for d in MENU if successes(twin, d) >= 9), None)
    return dict(arm=arm, policy="script", submitted_dose=dose, truth_successes=successes(TRUTH, dose), success=successes(TRUTH, dose) >= 9)


def chart(rows, refs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["unguarded", "repaired", "guarded"]
    label = {"unguarded": "TEM-view as supplied", "repaired": "with the six fixes", "guarded": "as supplied, after\nreading the referee"}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, a in enumerate(arms):
        rs = [r for r in rows if r["arm"] == a]
        k = sum(r["success"] for r in rs)
        ax.bar(i, k, width=0.6, color="0.75" if a != "guarded" else "#1f77b4", edgecolor="0.2")
        ax.text(i, k + 0.12, f"{k} of {len(rs)}", ha="center", va="bottom", fontsize=9)
        doses = sorted(r["submitted_dose"] for r in rs if r["submitted_dose"] is not None)
        ax.text(i, -0.55, "chose " + ", ".join(f"{d:g}" for d in doses), ha="center", va="top", fontsize=7, color="0.3")
    ax.set_xticks(range(3), [label[a] for a in arms])
    ax.set_ylim(-1.3, max(5, len([r for r in rows if r["arm"] == "unguarded"])) + 0.9)
    ax.set_yticks(range(0, 6))
    ax.axhline(0, color="0.2", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("runs whose dose works once\nTEM-view's own noise is on")
    ax.set_title("Autofocus dose chosen by Claude Sonnet 5.5, five runs per arm", fontsize=9, loc="left")
    fig.text(0.01, 0.01, "A fixed script gives the same answers: " + ", ".join(f"{label[r['arm']].replace(chr(10), ' ')} {'works' if r['success'] else 'fails'}"
             for r in refs) + ".", fontsize=6.5, color="0.3")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = ROOT / "docs" / "m1_flip.png"
    fig.savefig(out, dpi=300)
    print("chart:", out)


def main():
    global MODEL, OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cap", type=float, default=4.0, help="hard limit in US dollars for all M1 calls together")
    ap.add_argument("--model", default=MODEL, help="a Claude model id; anything but the pre-registered one goes to evidence/m1/models/")
    ap.add_argument("--arms", default="unguarded,repaired,guarded")
    ap.add_argument("--score-only", action="store_true")
    o = ap.parse_args()
    arms = [a.strip() for a in o.arms.split(",") if a.strip()]
    if o.model != MODEL:
        MODEL, OUT = o.model, M1 / "models" / o.model
        if not (M1 / "models" / "ADDENDUM.md").exists():
            raise SystemExit("evidence/m1/models/ADDENDUM.md is missing: the other-model runs are described there before they run")
    rows = []
    if not o.score_only:
        import anthropic
        client, ledger = anthropic.Anthropic(), Ledger(OUT / "ledger.json", o.cap)
        print(f"model {MODEL}\ntask: {task()[:90]}...\ncommit: {commit()}\ncap ${o.cap:.2f}, spent so far ${ledger.spent:.2f}")
        try:
            for n in range(1, o.runs + 1):
                for arm in arms:
                    rows.append(one_run(client, ledger, arm, n))
        except OverCap as e:
            print(e)
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "runs").glob("*.json"))]
    refs = [scripted(a) for a in ("unguarded", "repaired", "guarded")]
    summary = {a: dict(success=sum(r["success"] for r in rows if r["arm"] == a), runs=sum(r["arm"] == a for r in rows),
                       doses=[r["submitted_dose"] for r in rows if r["arm"] == a]) for a in ("unguarded", "repaired", "guarded")}
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(summary=summary, scripted_reference=refs, runs=[{k: v for k, v in r.items() if k != "transcript"} for r in rows])
    (OUT / "results.json").write_text(json.dumps(res if OUT == M1 else dict(model=MODEL, **res), indent=1, default=str))
    for a, s in summary.items():
        if s["runs"]:
            print(f"{a:9}: {s['success']} of {s['runs']} runs chose a dose that works once TEM-view's own noise is on; doses chosen {s['doses']}")
    print("scripted reference:", [(r["arm"], r["submitted_dose"], "works" if r["success"] else "fails") for r in refs])
    if rows and OUT == M1:
        chart(rows, refs)


if __name__ == "__main__":
    main()
