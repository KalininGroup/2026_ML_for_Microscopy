"""Separate conditional test. No model access unless --collect is explicit."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import validate_hybrid as v

OUT = v.OUT / "challenge"
NAMES = (v.SETS[0], v.ext.NAME)
JOBS = [
    (name, start + i, arm)
    for arm, start0, n in (("leak", 87000, 256), ("control", 89000, 24))
    for j, name in enumerate(NAMES)
    for start in [start0 + 1000 * j]
    for i in range(n)
]


def simulate(job):
    name, seed, arm = job
    stream = (name, seed)
    run, log, system, prompt = v.acquire(stream, rate=0 if arm == "control" else 0.10)
    record = v.snapshot(stream, run, log, system, prompt)
    if arm == "control" and any(k is not None for _, _, k in log):
        raise ValueError("Unexpected control injection")
    record.update(
        arm=arm,
        leaks=sum(
            d == "novelty" and k == "leak"
            for d, (_, _, k) in zip(run.decisions, log, strict=True)
        ),
    )
    return record, prompt, run, log


def screen(job):
    r, prompt, _, _ = simulate(job)
    return r, prompt if r["leaks"] or r["arm"] == "control" else ""


def selected(rows):
    seen = dict.fromkeys(NAMES, 0)
    for r in rows:
        if r["arm"] == "control":
            yield r
        elif r["leaks"] and seen[r["dataset"]] < 12:
            seen[r["dataset"]] += 1
            yield r


def frame(workers, cache=None, verify=False):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r, prompt in pool.map(screen, JOBS):
            rows.append(r)
            if cache and prompt and r["needs_review"]:
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f"{r['seed']}.txt").write_text(prompt)
            if len(rows) % 80 == 0:
                print(len(rows), "of", len(JOBS), flush=True)
    chosen = list(selected(rows))
    manifest = {**v.plan(OUT), "records": rows, "selected": [r["seed"] for r in chosen]}
    path = OUT / "inputs.json"
    if verify:
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Screened population changed")
    else:
        with path.open("x") as f:
            f.write(json.dumps(manifest, indent=2) + "\n")
    for name in NAMES:
        print(
            name,
            sum(x["dataset"] == name and x["leaks"] > 0 for x in rows),
            "qualifying scans.",
            sum(x["dataset"] == name and x["needs_review"] for x in chosen),
            "reviews.",
        )


def records():
    obj = json.loads((OUT / "inputs.json").read_text())
    rows = obj.pop("records")
    seeds = obj.pop("selected")
    chosen = list(selected(rows))
    if (
        obj != v.plan(OUT)
        or [(r["dataset"], r["seed"], r["arm"]) for r in rows] != JOBS
        or [x["seed"] for x in chosen] != seeds
    ):
        raise ValueError("Unexpected study plan")
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--collect", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.cache:
            parser.error("Provide the frozen prompt cache")
        v.collect_rows(records(), OUT, args.workers, args.cache)
    else:
        frame(args.workers, args.cache, args.verify)
