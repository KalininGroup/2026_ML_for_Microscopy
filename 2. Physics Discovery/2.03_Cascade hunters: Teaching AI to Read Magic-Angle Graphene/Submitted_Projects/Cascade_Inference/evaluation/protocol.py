"""The evaluator owns the ID mapping, CSV validation and metric calculation."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import cascade_hunters as ch
from cascade_hunters.score import score
import numpy as np

from src.synthetic import FIELDS, PER_LEVEL, _draw

BASE = ("theta", "eps", "w0w1")
FULL = BASE + tuple(k + "_sigma" for k in BASE)


def cases(split, key=""):
    if split == "dev":
        ids = ch.pseudo_ids("dev")
        if len(ids) != 60:
            raise ValueError("Incomplete development set")
        for pid in ids:
            root = ch.data_dir() / "pseudo/dev" / pid
            yield pid, {k: np.load(root / f"{k}.npy", allow_pickle=False).astype(float)
                        for k in FIELDS}, None
    else:
        for i in range(3 * PER_LEVEL[split]):
            yield f"{split}-{i}", *_draw(split, i, key)


def validate(rows, ids):
    if len(rows) != len(ids) or len(set(ids)) != len(ids) or not ids:
        raise ValueError("Expected one prediction per unique input")
    fields = FULL if set(rows[0]) == set(FULL) else BASE
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(fields):
            raise ValueError("Expected theta, eps, w0w1 and optionally all three sigmas")
        for k, value in row.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid numeric prediction for {k}")
            if k.endswith("_sigma") and value < 0:
                raise ValueError("Negative uncertainty")
    return fields


def write_csv(path, rows, ids):
    fields = validate(rows, ids)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("id", *fields))
        writer.writeheader()
        for pid, row in sorted(zip(ids, rows)):
            writer.writerow(dict(row, id=pid))


def evaluate(path, answers, n):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (["id", *BASE], ["id", *FULL]):
            raise ValueError("Invalid header")
        data = list(reader)
    ids = [row.pop("id") for row in data]
    rows = [{k: float(v) for k, v in row.items()} for row in data]
    validate(rows, ids)
    if set(ids) != set(answers):
        raise ValueError("ID mismatch")
    metrics = score(dict(zip(ids, rows)), answers)
    if set(metrics) != {"easy", "medium", "hard", "overall"} or any(
            metrics[level]["n"] != n or metrics[level]["missing"]
            for level in ("easy", "medium", "hard")):
        raise ValueError("Incomplete benchmark")
    return metrics


def pack(samples):
    """Shuffle the transport order and serialize only physical observables."""
    order = list(samples)
    secrets.SystemRandom().shuffle(order)
    payload = io.BytesIO()
    for pid in order:
        payload.write(b"+")
        for k in FIELDS:
            a = samples[pid][k]
            if not np.isfinite(a).all():
                raise ValueError("Invalid input array")
            np.save(payload, a, allow_pickle=False)
    # Stable fingerprint independent of transport order.
    digest = hashlib.sha256()
    for pid in sorted(order):
        digest.update(pid.encode())
        for k in FIELDS:
            digest.update(samples[pid][k].tobytes())
    return order, payload.getvalue(), digest.hexdigest()


def predict(method, config, payload):
    env = dict(CASCADE_HUNTERS_DATA=str(ch.data_dir()), HF_HUB_OFFLINE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    request = dict(config["params"], files=config.get("files", {}))
    command = [sys.executable, "-I", "-B", str(Path(__file__).with_name("worker.py").resolve()),
               method, str(config["seed"])]
    with tempfile.TemporaryDirectory() as cwd:
        # Stage only committed Python sources. Ignored local files are invisible.
        if method != "baseline":
            folder = Path("approaches") / method
            sources = subprocess.check_output(
                ["git", "ls-files", "-z", "--", str(folder)], text=True)
            for filename in sources.split("\0"):
                if filename.endswith(".py"):
                    path = Path(cwd) / Path(filename).relative_to(folder)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(subprocess.check_output(["git", "show", f"HEAD:{filename}"]))
        output = subprocess.run(command, cwd=cwd, env=env, check=True, timeout=1800,
                                input=json.dumps(request, allow_nan=False).encode() + b"\n" + payload,
                                stdout=subprocess.PIPE).stdout
    return [json.loads(line) for line in output.splitlines()]
