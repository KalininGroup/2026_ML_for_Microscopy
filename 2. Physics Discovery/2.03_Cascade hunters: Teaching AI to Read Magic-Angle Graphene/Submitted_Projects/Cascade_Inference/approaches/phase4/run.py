"""Orchestrate independent control and blinded real jobs. Never read association data as text."""
import argparse
import io
import json
from pathlib import Path
import os
import secrets
import subprocess
import sys
import tempfile

import numpy as np

from evaluation.protocol import pack, predict, validate
from evaluation.run import configuration, save, tracked

from .diagnostics import eligible
from .ledger import HERE, RUNS, checked, job, load, plain, sha
from .observables import triple

STUDY = Path("configs/phase4/study.json")
# Only prediction dependencies. No preparation, association, disclosure or plotting code.
FILES = ("phase4/observables", "phase4/matching", "phase4/diagnostics",
         "a3/extract", "a3/matcher", "a3/refs", "a4/features", "a4/models")
KEYS = ("bias", "gate", "didv")


def transport(samples):
    order = list(samples)
    secrets.SystemRandom().shuffle(order)
    payload = io.BytesIO()
    for key in order:
        payload.write(b"+")
        for k in KEYS:
            arr = np.array(samples[key][k], dtype=np.float64, order="C", copy=True)
            if not np.isfinite(arr).all():
                raise ValueError("Invalid physical observable")
            np.save(payload, arr, allow_pickle=False)
    return order, payload.getvalue()


def custom(samples, cfg, params, full):
    order, payload = transport(samples)
    command = [sys.executable, "-I", "-B", str(Path(__file__).with_name("worker.py").resolve())]
    env = {k: os.environ[k] for k in ("CASCADE_HUNTERS_DATA", "HF_HUB_OFFLINE", "OPENBLAS_NUM_THREADS",
                                     "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                     "MKL_NUM_THREADS")}
    request = json.dumps(dict(cfg=cfg, a3=params, full=full), allow_nan=False).encode() + b"\n"
    with tempfile.TemporaryDirectory(dir=plain(Path("scratch"))) as temp:
        for name in FILES:
            path = f"approaches/{name}.py"
            dest = Path(temp) / path
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(subprocess.check_output(["git", "show", "HEAD:" + path]))
        output = subprocess.run(command, cwd=temp, input=request + payload, env=env,
                                stdout=subprocess.PIPE, timeout=1800, check=True).stdout
    return dict(zip(order, map(json.loads, output.splitlines()), strict=True))


def canonical(samples, configs):
    ready = {i: eligible(s) for i, s in samples.items()}
    results = {i: {} for i in samples}
    for spec, cfg in configs.items():
        slug = spec.split("/")[0]
        modes = ("a4", "a4_small", "a4_large") if slug == "a4" else (slug,)
        batch = {}
        for i, choices in ready.items():
            for key in modes:
                tag = spec if key == slug else key
                results[i][tag] = None
                if key in choices:
                    y = choices[key]
                    batch[f"{i}/{tag}"] = dict(**y, current=np.zeros_like(y["didv"]))
        if batch:
            ids, payload, _ = pack(batch)
            rows = predict(slug, cfg, payload)
            validate(rows, ids)
            for key, row in zip(ids, rows, strict=True):
                index, tag = key.split("/", 1)
                results[int(index)][tag] = triple(row)
    return results


def real(uid):
    prep, record = checked(uid, "prepare")
    if record["n"] != 4:
        raise ValueError("Unexpected cohort")
    samples = {}
    for i in range(record["n"]):
        with np.load(plain(prep / f"map{i}.npz"), allow_pickle=False) as z:
            if tuple(z.files) != KEYS:
                raise ValueError("Unexpected private field")
            samples[i] = {k: z[k] for k in KEYS}
    return samples, sha(prep / "record.json")


def quantiles(rows):
    return {k: np.quantile([r[k] for r in rows], [0, .05, .5, .95, 1]).tolist()
            for k in ("rho", "dynamic", "rms", "a3_loss", "pca_rms")}


def controls(interval, cfg, params):
    from src.synthetic import training
    samples, truth = {}, {}
    for i in range(*interval):
        samples[i], truth[i] = training(i)
    predictions = custom(samples, cfg, params, False)
    rows = []
    for i in sorted(samples):
        result, label = predictions[i], truth[i]
        p = result["matching"]
        row = dict(level=label["level"], exact=tuple(p["point"]) == triple(label),
                   a3_loss=result["a3"]["loss"], pca_rms=result["a4"]["rms"],
                   **{k: p[k] for k in ("rho", "dynamic", "rms")})
        rows.append(row)
    summaries = {}
    for level in ("easy", "medium", "hard", "overall"):
        group = [r for r in rows if r["level"] == level or level == "overall"]
        summaries[level] = dict(n=len(group), exact=sum(r["exact"] for r in group), **quantiles(group))
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("controls", "fit"))
    parser.add_argument("--prepared")
    args = parser.parse_args()
    if (args.stage == "fit") != bool(args.prepared):
        parser.error("Pass --prepared only for experimental inference")
    if args.stage == "fit":
        if (HERE / "freeze.json").exists():
            raise RuntimeError("Predictions already frozen")
        for plan in RUNS.glob("p4-*/plan.json"):
            if load(plan)["stage"] == "fit":
                raise RuntimeError("Prior attempt in this checkout")
    cfg = tracked(STUDY)
    scope = ("training indices " + str(cfg["controls"]) + " half-open, diagnostic only"
             if args.stage == "controls" else "four stripped STM maps, no metadata or labels")
    with job(args.stage, scope, previous=args.prepared, config=cfg, seeds="31 frozen, random transport only") as (folder, record):
        configs = {spec: configuration(spec) for spec in cfg["canonical"]}
        record["configs"] = configs
        params = configs["a3/core"]["params"]
        if args.stage == "controls":
            summary = controls(cfg["controls"], cfg, params)
            save(folder / "controls.json", summary)
            record["n"] = summary["overall"]["n"]
            print(summary)
            return
        samples, record["preparation_sha256"] = real(args.prepared)
        record["n"] = len(samples)
        rows = custom(samples, cfg, params, True)
        save(folder / "profiles.json", rows)
        frozen = canonical(samples, configs)
        save(folder / "canonical.json", frozen)
        for i, result in rows.items():
            for method, spec in (("a3", "a3/core"), ("a4", "a4/direct")):
                canonical_point = frozen[i][spec]
                if canonical_point is None:
                    if method in result:
                        raise ValueError("Mismatched support")
                elif tuple(result[method]["point"]) != canonical_point:
                    raise ValueError("Canonical mismatch")
            if len(result["matching"]["primary"]["material"]) != 86:
                raise ValueError("Incomplete profile")
        record["excluded"] = {k: sum(r[k] is None for r in frozen.values()) for k in frozen[0]}
        record["reason"] = "uncovered physical support per methods.md"
        print("All experimental results remain private until the freeze.")


if __name__ == "__main__":
    main()
