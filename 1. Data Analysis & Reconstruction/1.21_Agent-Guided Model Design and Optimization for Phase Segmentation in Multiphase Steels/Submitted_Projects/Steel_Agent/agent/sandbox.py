"""Runs one training try in a separate process.
- no API keys in its environment, hard timeout, only train/val data is read by steelseg.train.
- NOTE: this is process isolation, not a real sandbox. In Colab the notebook also leaves the
  test images out of the checkout, so agent-written code cannot read them."""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from steelseg import logs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run_try(variant, vdir, try_no, hypothesis, reason, source, timeout_min):
    env = {k: v for k, v in os.environ.items() if "KEY" not in k and "TOKEN" not in k and "SECRET" not in k}
    env["PYTHONPATH"] = str(ROOT / "src")
    cmd = [sys.executable, "-m", "steelseg.train", "--variant", variant, "--dir", str(vdir),
           "--try", str(try_no), "--hypothesis", hypothesis, "--reason", reason, "--source", source]
    n_before = len(logs.read(variant, "runs.jsonl"))
    base = dict(run_id=None, variant=variant, try_no=try_no, hypothesis=hypothesis, reason=reason, source=source)
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout_min * 60 + 300, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        rec = base | dict(status="timeout", error=f"killed after {timeout_min + 5} min", train_minutes=timeout_min + 5)
        logs.append(variant, "runs.jsonl", rec)  # a killed try still counts and is logged
        return rec
    runs = logs.read(variant, "runs.jsonl")
    if len(runs) > n_before:
        return runs[-1]
    # process died before steelseg.train could log (e.g. out of memory)
    rec = base | dict(status="crashed", error=(p.stderr or "")[-3000:] or f"exit code {p.returncode}")
    logs.append(variant, "runs.jsonl", rec)
    return rec
