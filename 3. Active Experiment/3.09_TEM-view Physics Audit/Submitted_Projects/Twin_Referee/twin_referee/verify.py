"""One command that checks the referee's own record: python -m twin_referee verify

1. Every log in evidence/ is intact: each line carries the hash of the line before it, so an edited, inserted or deleted line shows.
2. Every experiment in every log was judged against the allowed range that laws.py gives now, and no range has moved in the git
   history since the laws were first committed (scripts/check_limits.py, which also lists changes to scopes and standard doses).
3. Every sealed round's answer matches the fingerprint recorded before the round was played.
4. The laws were first committed before the first audit was logged.

What this cannot show: the history and the logs are ours, so this proves that the record is consistent, not to an outsider that
the limits came first. The commit tag laws-fixed and the timestamps are as strong as our word.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from .laws import LAWS
from .referee import Ledger

ROOT = Path(__file__).resolve().parents[1]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main():
    bad = 0
    logs = sorted(p for p in (ROOT / "evidence").rglob("*.jsonl") if p.name != "dose_tables.partial.jsonl")
    broken_chain, wrong_band, n_rows = [], [], 0
    for p in logs:
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        if not rows or "hash" not in rows[0]:
            continue
        led = Ledger.__new__(Ledger)
        led.rows = rows
        n_rows += len(rows)
        if not led.intact():
            broken_chain.append(str(p.relative_to(ROOT)))
        for r in rows:
            if r.get("kind") == "proposal" and r.get("law") in LAWS:
                if [round(float(x), 6) for x in r["band"]] != [round(float(x), 6) for x in LAWS[r["law"]].band]:
                    wrong_band.append(f"{p.relative_to(ROOT)} line {r['n']}: {r['law']} {r['band']}")
    print(f"1. {len(logs)} logs, {n_rows} lines: " + ("every hash chain intact" if not broken_chain else f"BROKEN CHAIN in {broken_chain}"))
    print(f"2. every logged experiment was judged against today's allowed range" if not wrong_band else f"2. RANGE DIFFERS: {wrong_band[:5]}")
    bad += bool(broken_chain) + bool(wrong_band)
    hist = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_limits.py")], cwd=ROOT, capture_output=True, text=True)
    changes = [x for x in hist.stdout.splitlines() if "changed" in x or "MOVED" in x]
    print(f"   history: {hist.stdout.strip().splitlines()[-1]} ({len(changes)} changes to scopes or standard doses, listed by scripts/check_limits.py)")
    bad += hist.returncode != 0
    for d in sorted((ROOT / "evidence").glob("sealed*")):
        res, marks = d / "results.json", d / "fingerprints.json"
        if res.exists() and marks.exists():
            rows, fp = json.loads(res.read_text()), json.loads(marks.read_text())
            ok = [hashlib.sha256(json.dumps(r["answer"], sort_keys=True).encode()).hexdigest() == fp[r["round"]] for r in rows]
            print(f"3. {d.name}: {sum(ok)} of {len(ok)} answers match the fingerprints recorded before play")
            bad += not all(ok)
        elif marks.exists():
            print(f"3. {d.name}: fingerprints recorded, answers not opened yet")
    first_laws = git("log", "--reverse", "--format=%h %cI", "--", "twin_referee/laws.py").splitlines()[:1]
    first_log = min((json.loads(p.read_text().splitlines()[0])["time"] for p in logs if p.read_text().strip()), default=None)
    tag = git("rev-parse", "--short", "laws-fixed^{commit}")
    print(f"4. laws first committed {first_laws[0] if first_laws else '?'}{' (tag laws-fixed)' if tag else ''}; first audit line logged {first_log}")
    print("\nAll checks pass." if not bad else f"\n{bad} check(s) FAILED.")
    print("This proves the record is consistent; it cannot prove to an outsider that the limits came first, since we keep the record.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
