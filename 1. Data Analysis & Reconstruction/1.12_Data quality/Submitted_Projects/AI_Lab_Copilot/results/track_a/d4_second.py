"""Second retraining of the night job: as the first (d2_mixed.py), with the extended feature list of d4_features.py.

d2_mixed.py calls this as its last stage, after its verdict is on the track page. By hand, from the repo root:
    F:/Anaconda/envs/microhack/python.exe results/track_a/d4_second.py --hours 2.5 --workers 8     (resumable)
    ... --check        features, worker registration and file format
    ... --smoke        on the smoke folder of d2_mixed.py

Same training, choosing and level lists, same three recipes, levels, rule and val check. Reference: the winner of the first
retraining, or model_v1. The final mixed list is a fresh one (mix_final2), since the first verdict already used mix_final.
Output: <data>/d2/second/ (models with their feature names, scores, summary.md) and <data>/d2/verdict2.json and .md; nothing
is inserted anywhere. `tip_event.load_model` refuses these models until the detector computes the same features.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2_mixed as d  # first: sets the DLL folder and the repo path

import numpy as np

import d4_features

d.FEATURE_SETS["v2"] = (d4_features.NAMES, d4_features.temporal)  # at import, so that every worker has it
RECIPES = {f"{name}2": {**spec, "features": "v2"} for name, spec in d.CANDIDATES.items()}
NOTES = """
## Notes on the second retraining

- Features: the present list plus sudden-jump inputs and scene numbers (`results/track_a/d4_features.py`); double-image
  inputs: {twin}.
- The choosing list already served to choose the reference, so the reference is slightly favoured on it. The final mixed
  list is fresh. Official val was looked at a second time, as a check.
"""


def setup(smoke: bool) -> Path:
    """Point d2_mixed at the second run; returns the folder of the first one."""
    if smoke:
        d.use_smoke()
    first = d.OUT
    verdict = json.loads((first / "verdict1.json").read_text(encoding="utf-8"))
    if "inserted" not in verdict:
        raise RuntimeError("the first verdict is not on the track page")
    d.OUT = first / "second"
    d.OUT.mkdir(exist_ok=True)
    d.LISTS = {**d.LISTS, "final": "smoke_final2" if smoke else "mix_final2"}
    d.CANDIDATES = RECIPES
    if verdict["winner"]:
        d.REFERENCE = verdict["winner"]
        d.MODELS[d.REFERENCE] = first / f"model_{d.REFERENCE}.npz"
    return first


def final_list(first: Path, workers: int, deadline: float) -> None:
    """Build only the fresh final list; the others stay as the first run froze them, complete or not."""
    lists, marker = d.LISTS, d.OUT / "lists.json"
    d.LISTS = {"final": lists["final"]}
    try:
        if not d.stage_lists(workers, deadline):
            raise RuntimeError("the fresh final list is not ready; start again")
    finally:
        d.LISTS = lists
    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in (first / "lists.json", marker))
    if lists["train"] not in new["scans"]:
        keep = [lists[r] for r in ("train", "choose", "level")]
        for key in ("scans", "planned"):
            new[key] = {**{n: old[key][n] for n in keep}, **new[key]}
        d.write_json(marker, {**new, "complete": new["complete"] and old["complete"]})


def check() -> None:
    """Feature module, a worker's view of the feature set, and the model file's names."""
    import subprocess
    from concurrent.futures import ProcessPoolExecutor

    subprocess.run([sys.executable, str(Path(d4_features.__file__))], cwd=d.REPO, check=True,
                   env={**os.environ, "PYTHONPATH": str(d.REPO)})
    F, labels = d.load_set("tune")
    X = np.concatenate([d4_features.temporal(F[i], labels[i]["pixel_size_nm"])[103::40] for i in range(60)]).astype(np.float64)
    y = np.arange(len(X)) % 2 == 0
    rows = {"X": X, "y": y, "cls": np.arange(len(X)) % 5, "Xc": X, "yc": np.arange(len(X)) % 4 + 1, "names": d4_features.NAMES}
    d.TREE_DIVISOR = 100
    model = {**d.fit_candidate(rows, RECIPES["B2"]), "features": "v2"}
    with ProcessPoolExecutor(1, initializer=d._init, initargs=(model,)) as pool:
        p, final = pool.submit(d._score, (F[0], 1.0)).result()
    assert p.shape == (1024,) and np.isclose(final.sum(), 1.0)
    path = d.OUT / "check_second.npz"
    d.MODELS["check"] = path
    try:
        d.write_model(path, model, d4_features.NAMES, RECIPES["B2"])
        assert d.read_model("check")["features"] == "v2"
        with np.load(path) as a:
            assert str(a["names"]).split("|") == list(d4_features.NAMES)
    finally:
        path.unlink(missing_ok=True)
    print(f"second stage: {len(d4_features.NAMES)} features; all checks passed")


def main() -> int:
    """Run the second retraining; 1 if something failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hours", type=float, default=2.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        if args.smoke:
            d.use_smoke()
        check()
        return 0
    first = setup(args.smoke)
    held = d.lock()
    if held is None:
        d.log("another second retraining is alive; this one ends")
        return 0
    start = time.time()
    d.log(f"second retraining: process {os.getpid()}, budget {args.hours} h, {args.workers} workers, reference {d.REFERENCE}")
    timer = d.watchdog(args.hours + d.HARD_H)
    try:
        final_list(first, args.workers, start + 3600 * (args.hours - (0.05 if args.smoke else d.RESERVE_H)))
        candidates = d.stage_fits(start + 3600 * args.hours)
        if not candidates:
            raise RuntimeError("no candidate model, nothing to compare")
        d.stage_final(d.stage_choice(candidates, args.workers), args.workers)
        d.summary()
        with open(d.OUT / "summary.md", "a", encoding="utf-8") as stream:
            stream.write(NOTES.format(twin=", ".join(d4_features.TWIN_NAMES) or "off"))
        d.write_verdict(2)
        for name in ("verdict2.json", "verdict2.md"):
            shutil.copyfile(d.OUT / name, first / name)
    except Exception:
        d.log(f"second retraining FAILED\n{traceback.format_exc()}")
        return 1
    finally:
        timer.cancel()
    d.log(f"second retraining: end after {(time.time() - start) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
