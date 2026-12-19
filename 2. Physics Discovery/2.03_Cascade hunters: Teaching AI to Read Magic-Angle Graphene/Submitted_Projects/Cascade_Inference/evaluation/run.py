"""Run a committed experiment. Only the lead checkout can evaluate dev or a freeze."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time
import uuid

import cascade_hunters as ch
from cascade_hunters.score import report

from evaluation.check import REV, sha, verify
from evaluation.protocol import cases, evaluate, pack, predict, write_csv
from src.synthetic import VERSION, PER_LEVEL


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def revision():
    if git("status", "--porcelain"):
        raise RuntimeError("Commit the experiment and start from a clean checkout")
    return git("rev-parse", "HEAD")


def name(value):
    if not re.fullmatch("[a-z][a-z0-9_-]*", value):
        raise ValueError("Use a lowercase name with digits, underscores or hyphens")
    return value


def tracked(path):
    git("ls-files", "--error-unmatch", str(path))
    if path.absolute() != path.resolve():
        raise ValueError(f"Unexpected symlink at {path}")
    return json.loads(path.read_text())


def configuration(spec):
    method, variant = map(name, spec.split("/"))
    config = tracked(Path("configs") / method / (variant + ".json"))
    if type(config["seed"]) is not int or config["seed"] < 0 or not config["plan"].strip():
        raise ValueError("Provide a seed and predeclared plan")
    if not isinstance(config["params"], dict) or "files" in config["params"]:
        raise ValueError("Use a params object and top-level files map")
    if method == "baseline":
        if config["params"] or config.get("files"):
            raise ValueError("Official baseline takes no parameters")
    else:
        folder = Path("approaches") / method
        git("ls-files", "--error-unmatch", str(folder / "method.py"))
        if folder.resolve() != folder.absolute():
            raise ValueError("Invalid approach directory")
    for filename, digest in config.get("files", {}).items():
        path = Path("artifacts") / method / filename
        if (Path(filename).name != filename or path.resolve() != path.absolute()
                or not path.is_file() or sha(path) != digest):
            raise ValueError("Use a local, hash-pinned model file")
    return config


def plan(split, target):
    if split != "tune" and (not Path(".git").is_dir() or git("branch", "--show-current") != "main"):
        raise PermissionError("Lead main checkout required")
    if split == "holdout":
        freeze = tracked(Path("evaluation/freezes") / (name(target) + ".json"))
        specs = freeze["candidates"]
        if (freeze["frozen"] is not True or not freeze["decision"].strip() or
                not specs or len(specs) != len(set(specs)) or "baseline/official" not in specs):
            raise ValueError("Require reviewed freeze, decision rule and baseline")
    else:
        specs = [target]
    return {s: configuration(s) for s in specs}


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def run(split, target):
    start = time.monotonic()
    commit = revision()
    configs = plan(split, target)
    subprocess.run(["uv", "sync", "--check", "--offline", "--locked"], check=True)
    root = verify("theory")
    if ch.data_dir() != root or Path(sys.prefix) != Path.cwd() / ".venv":
        raise RuntimeError("Use the local .venv and pinned data")
    now = datetime.now(timezone.utc)
    uid = now.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex
    folder = Path("runs") / uid
    folder.mkdir(mode=0o700, parents=True)
    print(folder, flush=True)
    key = secrets.token_hex(32) if split == "holdout" else ""
    if key:
        # One fresh draw per frozen cohort. Retain privately for audit.
        save(folder / "private.json", {"key": key})
    record = dict(id=uid, started=now.isoformat(), revision=commit, dataset=REV,
                  protocol=VERSION, lock_sha256=sha(Path("uv.lock")), python=sys.version,
                  split=split, target=target, configs=configs, outputs={},
                  interpretation="pending review", limitations="pending review")
    if key:
        record["key_sha256"] = hashlib.sha256(key.encode()).hexdigest()
    save(folder / "plan.json", record)
    try:
        samples, answers = {}, {}
        for pid, sample, truth in cases(split, key):
            samples[pid], answers[pid] = sample, truth
        ids, payload, record["inputs_sha256"] = pack(samples)
        for spec, config in configs.items():
            t = time.monotonic()
            rows = predict(spec.split("/")[0], config, payload)
            path = folder / (spec.replace("/", ".") + ".csv")
            write_csv(path, rows, ids)
            record["outputs"][spec] = dict(csv=path.name, sha256=sha(path),
                                            seconds=time.monotonic() - t)
        # No answer file opened until every worker has exited and CSVs are sealed.
        if split == "dev":
            verify("pseudo/dev")
            answers = ch.dev_answers()
        if revision() != commit or plan(split, target) != configs:
            raise RuntimeError("Experiment changed during evaluation")
        for out in record["outputs"].values():
            path = folder / out["csv"]
            if sha(path) != out["sha256"]:
                raise ValueError("Prediction file changed")
            out["metrics"] = evaluate(path, answers, PER_LEVEL.get(split, 20))
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error=repr(exc))
        raise
    finally:
        record["seconds"] = time.monotonic() - start
        save(folder / "record.json", record)
    for spec, out in record["outputs"].items():
        print(spec, report(out["metrics"]), sep="\n")
    return folder


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["tune", "dev", "holdout"])
    parser.add_argument("target", help="method/config or a reviewed freeze name for holdout")
    args = parser.parse_args()
    run(args.split, args.target)
