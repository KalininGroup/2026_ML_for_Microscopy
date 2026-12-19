"""Measurement sets for our generated scans (work package A3): per-line features plus truth, no images.

    conda run -n microhack --no-capture-output python -m copilot.features.build tune          # whole list
    conda run -n microhack --no-capture-output python -m copilot.features.build train 0 2000  # entries 0..1999
    conda run -n microhack --no-capture-output python -m copilot.features.build               # self-check

    from copilot.features.build import load
    F, vis, labels = load("tune")     # (n, 1024, len(FEATURES)) float32, (n, 1024) float32, list of label dicts

A scan is regenerated from its seed-list entry (`copilot.official.datasets`), measured with
`copilot.features.lines.measure_scan`, and dropped: 12 MB of image become 90 kB of measurements. `vis[i, y]` is
the truth "how visible is the tip change on line y": max over the line of |contact image with the true tip -
contact image with the nominal tip| in nm (0 before the onset and on clean scans; the organisers call a line
observable above 0.3 nm).

Output: chunks of CHUNK entries, `<data>/features/<list>_<first entry>.npz`; finished chunks are skipped, so
an interrupted run resumes. <data> is env COPILOT_DATA, else ../HackathonNSF_ext/copilot_data next to the repo
(outside git; everything in it can be regenerated).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from copilot.official import datasets
from copilot.features.lines import FEATURES, measure_scan

DATA = Path(os.environ.get("COPILOT_DATA", datasets.REPO.parent / "HackathonNSF_ext" / "copilot_data"))
CHUNK = 100


def measure_entry(job: tuple[str, int], label=datasets.label, record=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Features (n_lines, n_features) float32, visibility (n_lines,) float32 and label of one list entry.

    `label(name, i)` makes the label; `record(lab, scan)` -> (trace, retrace) replaces the emulator's recording of the
    contact image (`results/track_a/d2_mixed.py`). The truth comes from the contact image, so it does not change.
    """
    name, i = job
    lab = label(name, i)
    scan = datasets.generate(lab)
    trace, retrace = record(lab, scan) if record else (scan["height_trace"], scan["height_retrace"])
    feats = measure_scan(trace, retrace, lab["pixel_size_nm"]).astype(np.float32)
    vis = np.zeros(feats.shape[0], np.float32)
    if lab["degradation_class"]:
        _, tips, twin = datasets._sim()
        px = lab["pixel_size_nm"]
        kind = tips.CLASSES[lab["degradation_class"]]
        schedule = tips.tip_schedule(kind, lab["onset_line"], **lab["tip_params"])
        y0 = lab["onset_line"]
        offset = np.array([s.z_offset_nm for s in schedule], np.float64)[:, None]
        clean = twin.dilate_rows(scan["true_surface"], tips.tip_schedule("clean", -1), px)
        vis[y0:] = np.abs(scan["ideal"].astype(np.float64) - offset - clean)[y0:].max(axis=1)
    return feats, vis, lab


def build(name: str, start: int = 0, stop: int | None = None, *, workers: int = 10,
          out: Path | None = None) -> Path:
    """Measure entries start..stop-1 of a list (whole chunks); return the output folder."""
    out = Path(out or DATA / "features")
    out.mkdir(parents=True, exist_ok=True)
    stop = datasets.LISTS[name]["n"] if stop is None else stop
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")  # inherited by the workers: no oversubscription
    with ProcessPoolExecutor(workers) as pool:
        for first in range(start - start % CHUNK, stop, CHUNK):
            target = out / f"{name}_{first:05d}.npz"
            if target.is_file():
                continue
            t0 = time.perf_counter()
            last = min(first + CHUNK, datasets.LISTS[name]["n"])
            done = list(pool.map(measure_entry, [(name, i) for i in range(first, last)]))
            partial = target.with_name(target.name + ".partial")
            with open(partial, "wb") as stream:
                np.savez_compressed(stream, features=np.stack([d[0] for d in done]),
                                    vis=np.stack([d[1] for d in done]),
                                    labels=json.dumps([d[2] for d in done]), names=json.dumps(FEATURES))
            os.replace(partial, target)
            print(f"{target.name}: {last - first} scans in {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def load(name: str, *, folder: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """All finished chunks of a list, in entry order: features, vis, labels."""
    files = sorted(Path(folder or DATA / "features").glob(f"{name}_[0-9]*.npz"))  # digits: "train_*" would take train_sparse too
    if not files:
        raise FileNotFoundError(f"no chunks of list {name}; run python -m copilot.features.build {name}")
    feats, vis, labels = [], [], []
    for f in files:
        with np.load(f) as a:
            if tuple(json.loads(str(a["names"]))) != FEATURES:
                raise ValueError(f"{f.name} was built with other features; delete it and rebuild")
            feats.append(a["features"])
            vis.append(a["vis"])
            labels += json.loads(str(a["labels"]))
    return np.concatenate(feats), np.concatenate(vis), labels


def _self_check() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        global CHUNK
        CHUNK = 10  # workers=1 below, so the changed value is the one in use
        build("tune", 0, 10, workers=1, out=Path(tmp))
        F, vis, labels = load("tune", folder=Path(tmp))
        assert F.shape == (10, 1024, len(FEATURES)) and vis.shape == (10, 1024) and np.isfinite(F).all()
        assert [lab["scan_id"] for lab in labels] == [f"tune_{i:05d}" for i in range(10)]
        for lab, v in zip(labels, vis):
            y0 = lab["onset_line"]
            if lab["degradation_class"] == 0:
                assert not v.any()
            else:
                assert not v[:y0].any() and v[y0:].max() >= 0, lab["scan_id"]
        seen = [(lab["degradation_class"], float(v.max())) for lab, v in zip(labels, vis)]
        print("class, max visibility nm:", [(c, round(m, 2)) for c, m in seen])
        assert any(m > 0.3 for c, m in seen if c), "no damaged scan is observable"
        again = measure_entry(("tune", 3))
        assert np.array_equal(again[0], F[3]) and np.array_equal(again[1], vis[3]), "not reproducible"
        assert build("tune", 0, 10, workers=1, out=Path(tmp)) == Path(tmp)  # resume: nothing to do
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(sys.argv[1], *(int(a) for a in sys.argv[2:4]))
    else:
        _self_check()
