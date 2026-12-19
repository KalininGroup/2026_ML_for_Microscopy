"""Freeze four sets of scans, then collect only the decisions needed for selective review.

Only --collect can call Claude. All scoring uses the stored IDs and the offline simulator.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "src")]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import transfer_benchmark as transfer

from experiments import paired_review as old
from experiments import raeder_cafm as ext
from sampling import default_features
from transfer import cyclic_check, loop_span
from twin import ArrayTwin

OUT = old.ROOT / "experiments" / "validation"
SETS = (transfer.CAFM, *transfer.PTO)
JOBS = tuple(
    job
    for i in range(24)
    for job in [
        (SETS[0], 81000 + i * 2),
        (SETS[1], 82000 + i),
        (SETS[2], 83000 + i),
        (SETS[3], 84000 + i),
        (SETS[0], 81001 + i * 2),
    ]
)
PTO_SYSTEM = "You are an independent reviewer of cyclic piezoresponse measurements. Use only the supplied measurements. Return the requested JSON and nothing else."
PTO_TASK = """Review one simulated band-excitation piezoresponse spectroscopy scan on a PbTiO3 sample. Mark individual faulty measurements to exclude from a response map. Catch as many corrupted readings as possible while preserving real sample features. The instrument has no sustained tip failure. Individual measurements may have transient artifacts. Valid curves can vary in amplitude, offset and hysteresis, and cycles need not repeat perfectly. Do not reject a point just for being unusual. Inspect every entire curve, comparing corresponding phases across cycles, and consider nearby or repeated sites if useful.
Each line gives a 1-based reading ID, row, column, absolute peak in recording units and {n} signed samples in acquisition order. There are {cycles} consecutive cycles of {period} samples per curve. Applied voltages in V for one cycle: {bias}. Multiply each sample by its peak divided by 1000 to recover the response in recording units. Rows are in measurement order. Classify each reading as keep or discard, even at repeated sites. Return only {{"discard":[...]}} with the unique integer reading IDs to discard, in ascending order. Use [] if none.
"""


@lru_cache(None)
def features(name):
    if name == ext.NAME:
        return ext.features()
    image = (
        old.scope.threshold_sweep.sample()[0]
        if name == SETS[0]
        else transfer.data(name)[0]
    )
    return default_features(image, 11)


def pto_instructions(v):
    p = next(
        i
        for i in range(2, len(v) // 3 + 1)
        if len(v) % i == 0 and np.allclose(v[:-i], v[i:])
    )
    return PTO_TASK.format(
        n=len(v), cycles=len(v) // p, period=p, bias=" ".join(f"{x:g}" for x in v[:p])
    )


def decode(line, n):
    items = line.split()
    if len(items) != n + 4:
        raise ValueError("Unexpected length")
    return np.array(items[4:], float) * float(items[3]) / 1000


class Cycles(old.SharedInput):
    def measure(self, r, c):
        raw = self.twin.measure(r, c)
        peak = float(np.max(np.abs(raw)))
        if not (peak > 0 and raw.size in (192, 256) and np.isfinite(raw).all()):
            raise ValueError("Invalid cyclic reading")
        values = np.rint(raw / peak * 1000).astype(int)
        line = f"{len(self.lines) + 1} {r} {c} {peak:.8g} " + " ".join(map(str, values))
        self.lines.append(line)
        return decode(line, len(raw))


def acquire(job, rate=0.10):
    name, seed = job
    if name == ext.NAME:
        return ext.acquire(seed, old, rate=rate)
    if name == SETS[0]:
        run, log, prompt = old.acquire(seed, rate=rate)
        return run, log, old.SYSTEM, prompt
    if name not in transfer.PTO:
        raise ValueError(name)
    image, spectra, voltage = transfer.data(name)
    twin = old.scope.AnyKindTwin(
        ArrayTwin(image, spectra, voltage),
        rate=rate,
        kinds=old.scope.NEW_KINDS,
        seed=seed,
    )
    shared = Cycles(twin)
    run = old.run_checked(
        shared,
        loop_span,
        "spread",
        seed=seed,
        n_seed=10,
        budget=40,
        shape_fn=cyclic_check(voltage),
        make_features=lambda *_: features(name),
    )
    if len(shared.lines) != 50:
        raise ValueError("Incomplete PTO scan")
    for i, (line, (r, c, _)) in enumerate(zip(shared.lines, twin.log, strict=True)):
        if (
            list(map(int, line.split()[:3])) != [i + 1, r, c]
            or (r, c) != tuple(run.measured[i])
            or loop_span(decode(line, len(voltage))) != run.values[i]
        ):
            raise ValueError("Unmatched measurement")
    prompt = pto_instructions(voltage) + "\n".join(shared.lines) + "\n"
    return run, twin.log, PTO_SYSTEM, prompt


def snapshot(job, run, log, system, prompt):
    rec = old.record(job[1], run, log, prompt)
    rec.update(
        dataset=job[0],
        input_sha256=old.digest(system + "\n" + prompt),
        needs_review="novelty" in run.decisions,
        target_sha256=hashlib.sha256(run.truth.astype("<f8").tobytes()).hexdigest(),
    )
    return rec


def prepare(job):
    run, log, system, prompt = acquire(job)
    return snapshot(job, run, log, system, prompt), prompt


def verify_record(row, record):
    if row != record:
        raise ValueError(
            f"Input mismatch for {row['seed']}. Check dependency versions."
        )


EXTRA = tuple((ext.NAME, i) for i in range(86000, 86048))


def layout(external):
    return (OUT / "raeder", EXTRA) if external else (OUT, JOBS)


def plan(folder):
    return {
        "model": old.MODEL,
        "protocol_sha256": old.digest((folder / "protocol.md").read_text()),
    }


def records(external=False):
    folder, jobs = layout(external)
    frozen = json.loads((folder / "inputs.json").read_text())
    rows = frozen.pop("records")
    if frozen != plan(folder) or [(r["dataset"], r["seed"]) for r in rows] != list(
        jobs
    ):
        raise ValueError("Changed validation plan")
    return rows


def freeze(workers, cache, external=False):
    folder, jobs = layout(external)
    rows = []
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        for row, prompt in pool.map(prepare, jobs):
            if cache and row["needs_review"]:
                (cache / f"{row['seed']}.txt").write_text(prompt)
            rows.append(row)
            if len(rows) % 20 == 0:
                print("Locked", len(rows), "of", len(jobs), flush=True)
    with (folder / "inputs.json").open("x") as f:
        f.write(json.dumps({**plan(folder), "records": rows}, indent=2) + "\n")
    for name in dict.fromkeys(job[0] for job in jobs):
        rr = [r for r in rows if r["dataset"] == name]
        print(
            name,
            len(rr),
            "scans",
            sum(r["needs_review"] for r in rr),
            "with candidates",
        )


def response_path(row):
    if row.get("arm") in {"leak", "control"}:
        return OUT / "challenge" / "replies" / f"{row['seed']}.json"
    return layout(row["dataset"] == ext.NAME)[0] / "replies" / f"{row['seed']}.json"


def load_response(row):
    p = response_path(row)
    if not row["needs_review"]:
        if p.exists():
            raise ValueError("Unexpected response on a scan without candidates")
        return set()
    return old.check_reply(row, json.loads(p.read_text()))


def request(row, cache):
    dest = response_path(row)
    if not row["needs_review"] or dest.exists():
        load_response(row)
        return
    system = old.SYSTEM if row["dataset"] in (SETS[0], ext.NAME) else PTO_SYSTEM
    if cache:
        prompt = (cache / f"{row['seed']}.txt").read_text()
    else:
        if "arm" in row:
            raise ValueError("Challenge collection requires its frozen prompt cache")
        rec, prompt = prepare((row["dataset"], row["seed"]))
        verify_record(row, rec)
    if old.digest(system + "\n" + prompt) != row["input_sha256"]:
        raise ValueError("Input was modified")
    cmd = [
        "claude",
        "-p",
        "--safe-mode",
        "--restricted",
        "--strict-mcp-config",
        "--no-chrome",
        "--disable-slash-commands",
        "--tools",
        "",
        "--permission-mode",
        "dontAsk",
        "--model",
        old.MODEL,
        "--effort",
        "medium",
        "--no-session-persistence",
        "--system-prompt",
        system,
        "--output-format",
        "json",
        "--max-budget-usd",
        "0.30",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        res = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            cwd=tmp,
            capture_output=True,
            timeout=300,
            check=False,
        )
    if res.returncode:
        raise RuntimeError(
            f"Request {row['seed']} failed: " + (res.stderr or res.stdout)[:300]
        )
    ans = json.loads(res.stdout)
    if (
        ans.get("is_error")
        or ans["subtype"] != "success"
        or list(ans["modelUsage"]) != [old.MODEL]
        or ans["num_turns"] != 1
    ):
        raise RuntimeError(
            f"Unexpected response on {row['seed']}: " + str(ans.get("subtype"))
        )
    item = {
        "model": old.MODEL,
        "input_sha256": row["input_sha256"],
        "reply": ans["result"],
    }
    with dest.open("x") as f:
        f.write(json.dumps(item, indent=2) + "\n")
    old.check_reply(row, item)
    print("Validated", row["seed"], flush=True)


def collect(workers, cache, external=False):
    rows = records(external)
    folder, _ = layout(external)
    collect_rows(rows, folder, workers, cache)


def collect_rows(rows, folder, workers, cache):
    with tempfile.TemporaryDirectory() as tmp:
        auth = json.loads(
            subprocess.check_output(["claude", "auth", "status", "--json"], cwd=tmp)
        )
    if (
        not auth.get("loggedIn")
        or auth.get("authMethod") != "claude.ai"
        or auth.get("subscriptionType") != "pro"
    ):
        raise RuntimeError("Expected the existing Claude Pro session")
    if any(
        os.getenv(k)
        for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
    ):
        raise RuntimeError("Unexpected provider override")
    (folder / "replies").mkdir(exist_ok=True)
    missing = []
    for r in rows:
        if r["needs_review"] and not response_path(r).exists():
            missing.append(r)
        else:
            load_response(r)
    print(len(missing), "reviews pending", flush=True)
    workers = min(3, workers)
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(missing), workers):
            list(pool.map(lambda r: request(r, cache), missing[i : i + workers]))
    print("All planned reviews validated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--collect", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    (freeze if args.freeze else collect)(args.workers, args.cache, args.external)
