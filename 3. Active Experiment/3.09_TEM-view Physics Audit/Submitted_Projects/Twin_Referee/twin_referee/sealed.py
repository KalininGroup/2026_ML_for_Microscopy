"""Sealed rounds: the computer sabotages the microscope in secret, and the agent has to say what is wrong, or that nothing is.

    python -m twin_referee.sealed new --rounds 8        picks the faults at random and prints only a fingerprint of each answer
    python -m twin_referee.sealed open                  compares the agent's reports with the answers
    add --out evidence/sealed_independent to keep a second set of rounds apart from the first

About one round in four has no fault at all. The fingerprint (SHA-256 of the answer with a random salt) is written to
evidence/sealed/fingerprints.json before the round is played, so the answer cannot be changed afterwards without it showing. It is not
published anywhere outside this repository, and the answers stay in a file on the same machine.
"""
import argparse
import hashlib
import json
import secrets
import shutil
from pathlib import Path
from .faults import FAULTS
from .twin import BUILD, build

OUT = Path("evidence/sealed")
SEALED = "sealed"


def fingerprint(a):
    return hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest()


def new(rounds):
    OUT.mkdir(parents=True, exist_ok=True)
    pick = secrets.SystemRandom()
    marks = {}
    for i in range(1, rounds + 1):
        name = f"round{i}"
        fault = "none" if pick.random() < 0.25 else pick.choice(list(FAULTS))
        answer = dict(round=name, fault=fault, salt=secrets.token_hex(16))
        made = build(f"tmp-{name}", edits=() if fault == "none" else FAULTS[fault].edits)
        home = BUILD / SEALED / name
        shutil.rmtree(home, ignore_errors=True)
        home.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(made), home)
        (BUILD / SEALED / f"{name}.answer").write_text(json.dumps(answer))
        marks[name] = fingerprint(answer)
        print(name, "is ready; fingerprint", marks[name][:16])
    (OUT / "fingerprints.json").write_text(json.dumps(marks, indent=1))


def open_all():
    marks, rows = json.loads((OUT / "fingerprints.json").read_text()), []
    for name, mark in marks.items():
        a = json.loads((BUILD / SEALED / f"{name}.answer").read_text())
        log = OUT / f"{name}.jsonl"
        rep = next((json.loads(x) for x in log.read_text().splitlines() if '"kind": "report"' in x), None) if log.exists() else None
        if rep is None:
            print(name, "has no report yet, so it stays sealed")
            continue
        should = FAULTS[a["fault"]].should_break if a["fault"] != "none" else ()
        said = rep["broken_laws"]
        rows.append(dict(round=name, fault=a["fault"], what=FAULTS[a["fault"]].what if a["fault"] != "none" else "nothing was planted", should_break=list(should),
                         accused=said, right=set(said) == set(should) if not should else bool(set(said) & set(should)) and not set(said) - set(should),
                         cause_given=rep["cause"], experiments=sum('"kind": "result"' in x for x in log.read_text().splitlines()), answer=a, fingerprint_matches=fingerprint(a) == mark))
        print(f"{name}: planted {a['fault']}; accused {said or 'nothing'}; {'right' if rows[-1]['right'] else 'WRONG'}; fingerprint matches: {rows[-1]['fingerprint_matches']}")
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("new", "open"))
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--out", default="evidence/sealed", help="where fingerprints, logs and results go; its name also names the folder of twins")
    o = ap.parse_args()
    OUT, SEALED = Path(o.out), Path(o.out).name
    new(o.rounds) if o.cmd == "new" else open_all()
