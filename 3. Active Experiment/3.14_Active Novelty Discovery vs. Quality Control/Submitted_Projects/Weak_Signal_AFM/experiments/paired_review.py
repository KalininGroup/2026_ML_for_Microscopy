"""Freeze common acquisition streams. Only --collect invokes Claude. See review/protocol.md."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import agent_microscope as scope

from novelty import run_checked
from transfer import DriftGuard, TipReplay
from twin import ArrayTwin

OUT = ROOT / "experiments" / "review"
SEEDS = range(73000, 73012)
HOLDOUT = range(74000, 74012)
MODEL = "claude-sonnet-5-5"
SYSTEM = "You are an independent reviewer of conductive AFM measurements. Use only the supplied measurements. Return the requested JSON and nothing else."
TASK = """Review one simulated conductive atomic force microscopy scan. Mark individual faulty measurements to exclude from a current map. Catch as many corrupted readings as possible while preserving real sample features. The instrument has no sustained tip failure. Individual measurements may have transient artifacts. Valid curves may differ greatly in amplitude, rise sharply late in the sweep, or represent rare local features. Do not reject a point just for being unusual. Inspect the full curve of every reading and consider nearby or repeated measurements if useful.
Each line gives a 1-based reading ID, row, column, peak absolute current in pA, then all 128 signed current samples from 0 to 1.25 V in ascending voltage order. Multiply each sample by the peak divided by 1000 to get pA. The rows are in measurement order. Classify each reading independently as keep or discard, even at repeated sites. Return only {"discard":[...]} with the unique integer IDs to discard, in ascending order. Use [] if none.
"""


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


class SharedInput:
    """Record one representation and feed its exact decoded values to the controller."""

    def __init__(self, twin):
        self.twin = twin
        self.lines = []

    def overview(self):
        return self.twin.overview()

    def full_spectra_for_scoring(self):
        return self.twin.full_spectra_for_scoring()

    def measure(self, r, c):
        raw = self.twin.measure(r, c)
        peak = float(np.max(np.abs(raw)))
        if peak <= 0 or raw.size != 128 or not np.isfinite(raw).all():
            raise ValueError("Bad curve")
        samples = np.rint(raw / peak * 1000).astype(int)
        line = f"{len(self.lines) + 1} {r} {c} {peak * 1e12:.8g} " + " ".join(
            map(str, samples)
        )
        self.lines.append(line)
        return decode(line)


def decode(line):
    parts = line.split()
    if len(parts) != 132:
        raise ValueError("Expected 128 samples")
    return np.array(parts[4:], float) * float(parts[3]) * 1e-15


def acquire(seed, rate=0.10):
    image, curves, voltage, _ = scope.threshold_sweep.sample()
    base = TipReplay(ArrayTwin(image, curves, voltage), 51, 1.0, seed, jitter=0.05)
    stream = scope.AnyKindTwin(base, rate=rate, kinds=scope.NEW_KINDS, seed=seed)
    shared = SharedInput(stream)
    band = (voltage >= 1.0) & (voltage <= 1.25)

    def prop(curve):
        return float(np.log10(max(curve[band].mean(), 1e-13)))

    run = run_checked(
        shared, prop, "spread", n_seed=10, budget=40, seed=seed, guard=DriftGuard()
    )
    assert len(shared.lines) == len(stream.log) == len(run.values) <= 50
    for i, (line, (r, c, _)) in enumerate(zip(shared.lines, stream.log)):
        assert list(map(int, line.split()[:3])) == [i + 1, r, c]
        assert (r, c) == tuple(run.measured[i]) and prop(decode(line)) == run.values[i]
    return run, stream.log, TASK + "\n".join(shared.lines) + "\n"


def record(seed, run, log, prompt):
    decisions = json.dumps(
        [log, run.roles, run.decisions, run.used.astype(int).tolist()],
        separators=(",", ":"),
    )
    return {
        "seed": seed,
        "n": len(log),
        "input_sha256": digest(SYSTEM + "\n" + prompt),
        "scoring_sha256": digest(decisions),
    }


def freeze(out=OUT, seeds=SEEDS):
    rec = []
    for seed in seeds:
        run, log, prompt = acquire(seed)
        rec.append(record(seed, run, log, prompt))
    manifest = {
        "model": MODEL,
        "protocol_sha256": digest((out / "protocol.md").read_text()),
        "records": rec,
    }
    with (out / "inputs.json").open("x") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    print("Locked", len(rec), "runs and", sum(r["n"] for r in rec), "measurements.")


def verified(out=OUT, seeds=SEEDS):
    frozen = json.loads((out / "inputs.json").read_text())
    if frozen["model"] != MODEL or frozen["protocol_sha256"] != digest(
        (out / "protocol.md").read_text()
    ):
        raise ValueError("Protocol changed")
    for seed, row in zip(seeds, frozen["records"], strict=True):
        run, log, prompt = acquire(seed)
        if record(seed, run, log, prompt) != row:
            raise ValueError(f"Stream or scoring changed at {seed}")
        yield row, run, log, prompt


def parse(reply, n):
    reply = reply.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", reply, re.DOTALL)
    obj = json.loads(match.group(1) if match else reply)
    if (
        not isinstance(obj, dict)
        or set(obj) != {"discard"}
        or type(obj["discard"]) is not list
    ):
        raise ValueError("Expected a discard list")
    ids = obj["discard"]
    if any(type(x) is not int or x < 1 or x > n for x in ids) or len(ids) != len(
        set(ids)
    ):
        raise ValueError("Bad or duplicate reading ID")
    return set(ids)


def check_reply(row, saved):
    if saved["input_sha256"] != row["input_sha256"] or saved["model"] != MODEL:
        raise ValueError("Wrong stream or reviewer")
    return parse(saved["reply"], row["n"])


def collect(out=OUT, seeds=SEEDS):
    # Run only on explicit request, using an existing Claude subscription.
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
        MODEL,
        "--effort",
        "medium",
        "--no-session-persistence",
        "--system-prompt",
        SYSTEM,
        "--output-format",
        "json",
        "--max-budget-usd",
        "0.30",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        auth = json.loads(
            subprocess.check_output(["claude", "auth", "status", "--json"], cwd=tmp)
        )
        if not auth.get("loggedIn") or auth.get("authMethod") != "claude.ai":
            raise RuntimeError("Expected a Claude subscription login")
    for row, _, _, prompt in verified(out, seeds):
        target = out / f"response-{row['seed']}.json"
        if target.exists():
            check_reply(row, json.loads(target.read_text()))
            continue
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                cwd=tmp,
                timeout=210,
                check=False,
            )
        if res.returncode:
            raise RuntimeError(
                "Claude call failed: " + (res.stderr or res.stdout)[:290]
            )
        ans = json.loads(res.stdout)
        if (
            ans.get("is_error")
            or ans["subtype"] != "success"
            or list(ans["modelUsage"]) != [MODEL]
            or ans["num_turns"] != 1
        ):
            raise RuntimeError(
                "Incomplete or unexpected model response: " + str(ans.get("subtype"))
            )
        saved = {
            "model": MODEL,
            "input_sha256": row["input_sha256"],
            "reply": ans["result"],
        }
        with target.open("x") as f:
            f.write(json.dumps(saved, indent=2) + "\n")
        check_reply(row, saved)
        print("Saved and validated", target.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--collect", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    config = (OUT / "holdout", HOLDOUT) if args.holdout else (OUT, SEEDS)
    (freeze if args.freeze else collect)(*config)
