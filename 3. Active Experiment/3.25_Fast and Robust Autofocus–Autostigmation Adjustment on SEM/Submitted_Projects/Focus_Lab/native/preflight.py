"""Verify the evaluator inputs and fixed transitions. No policy is evaluated.
Set KG_UP to the upstream checkout and SEM_DATA to the extracted V1 folder.
Run python -I -B preflight.py from an environment with the benchmark dependencies.
"""
import csv
import hashlib
import io
import itertools
import json
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["SEM_DATA"])
UP = Path(os.environ["KG_UP"])
sys.path.insert(0, str(UP))
from sem_fastgym import SEMFastGym
from sem_fastgym.actions import Action as A
from sem_fastgym.env import SEMGridEnv

FOLD = UP / "configs/folds_cv5.json"
V = "vol_01"
ZERO = (0, 0, 0)
REV = "95d5048c8623050ba747a8a16940952c23c87350"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build_cases():
    volumes = read_csv(DATA / "volumes.csv")
    ids = {v["volume_id"] for v in volumes}
    assert len(volumes) == len(ids) == 40
    folds = json.loads(FOLD.read_text(encoding="utf-8-sig"))["folds"]
    held = {}
    assert {f["fold"] for f in folds} == set(range(5))
    for f in folds:
        train, val = f["train"], f["val"]
        assert len(train) == 32 and len(val) == 8
        assert set(train).isdisjoint(val) and set(train) | set(val) == ids
        for vol in val:
            assert vol not in held
            held[vol] = f["fold"]
    assert set(held) == ids
    cases, sizes, dates, sources = [], Counter(), Counter(), {}
    for meta in volumes:
        vol, date = meta["volume_id"], meta["acquired_date"]
        size = int(meta["grid_size"])
        h = size // 2
        sizes[size] += 1
        dates[date] += 1
        path = DATA / vol / "dataset_labels.csv"
        sources[vol] = digest(path.read_bytes())
        labels = read_csv(path)
        coords = {tuple(int(r[c]) for c in ("iz", "ix", "iy")) for r in labels}
        assert len(coords) == len(labels) == int(meta["n_images"]) == size**3
        assert coords == set(itertools.product(range(-h, h+1), repeat=3))
        names = {r["filename"] for r in labels}
        assert len(names) == len(labels)
        assert names <= {p.name for p in path.parent.iterdir() if p.is_file()}
        for z, x, y in coords:
            key = digest(f"325-v1|{vol}|{z}|{x}|{y}".encode())
            cases.append((key, held[vol], vol, date, z, x, y, int(max(abs(x), abs(y)) >= 3)))
    cases.sort()
    assert len(set(c[0] for c in cases)) == len(cases) == 25346
    assert sum(c[-1] for c in cases) == 16896
    assert sum(c[4:7] == ZERO for c in cases) == 40
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["case_id", "outer_fold", "volume", "session", "z", "x", "y", "strong_stig"])
    writer.writerows(cases)
    payload = output.getvalue().encode()
    return payload, dict(n=len(cases), volumes=len(volumes), grid_counts=dict(sizes),
                         session_volumes=dict(dates), starts_per_fold=dict(Counter(c[1] for c in cases)),
                         strong_stig=sum(c[-1] for c in cases), zero_starts=40,
                         starts_sha256=digest(payload), fold_sha256=digest(FOLD.read_bytes()),
                         volumes_sha256=digest((DATA / "volumes.csv").read_bytes()),
                         label_sha256=sources)


def reset(g, t, z=0):
    frame, _ = g.reset(seed=325, options={"start": (z, 0, 0)})
    _, info = t.reset(seed=325, options={"grid_id": V, "start": (z*20, 0, 0)})
    assert frame.shape == (388, 388, 1)
    assert g.sim.steps == 1 and info["steps"] == 0
    return frame


def check(cap):
    g = SEMFastGym(DATA, volume_id=V, max_steps=cap, open_world_margin=2, action_mode="discrete13")
    j = SEMFastGym(DATA, volume_id=V, max_steps=cap, open_world_margin=2, action_mode="delta_box")
    t = SEMGridEnv(dataset_root=DATA, grid_ids=[V], action_set="full13", max_steps=cap,
                   out_of_bounds="infinite_bound_beam", area_margin=2)
    # Only the training engine's counter and position are tested outside the grid.
    # This dummy table is never used for image comparisons or policy decisions.
    t.set_out_of_bounds_tables({V: (np.ones((11, 11, 11, 2), dtype=np.float32), 2)})
    report = {}
    try:
        reset(g, t)
        g.step(int(A.FOCUS_POS_FINE))
        seq, *_ = g.step(int(A.STIGX_NEG_FINE))
        j.reset(seed=325, options={"start": ZERO})
        one, *_ = j.step(np.array([.5, -.5, 0, -1], dtype=np.float32))
        assert np.array_equal(seq, one) and g.sim.rel_pos == j.sim.rel_pos == (1, -1, 0)
        assert (g.sim.steps, j.sim.steps) == (3, 2)
        report["same_final_pixels"] = {"sequential_requests": 3, "joint_requests": 2}
        again, *_ = j.step(np.array([0, 0, 0, -1], dtype=np.float32))
        assert np.array_equal(again, one) and j.sim.steps == 3
        _, _, term, trunc, _ = j.step(np.array([0, 0, 0, 1], dtype=np.float32))
        assert term and not trunc and j.sim.steps == 3
        report["repeat_charged"] = True
        for action in (A.STOP, A.FOCUS_NEG_FINE if cap % 2 == 0 else A.FOCUS_POS_FINE):
            last = reset(g, t)
            for k in range(cap - 1):
                move = int(A.FOCUS_NEG_FINE if k % 2 else A.FOCUS_POS_FINE)
                last, _, u, w, _ = g.step(move)
                _, _, a, b, _ = t.step(move)
                assert not any((u,w,a,b))
            assert g.sim.steps == cap
            returned, _, u, w, _ = g.step(int(action))
            _, _, a, b, info = t.step(int(action))
            assert g.sim.steps == info["steps"] == cap and np.array_equal(last, returned)
            assert (u, w) == (a, b) == (action == A.STOP, action != A.STOP)
            if action == A.STOP:
                assert g.sim.result.success == info["success"] == (cap % 2 == 1)
            else:
                assert g.sim.result.outcome == "truncated"
                assert info["z"] != 20*g.sim.rel_pos[0]
            report["stop_at_cap" if action == A.STOP else "excess_move"] = dict(
                raw_count=g.sim.steps, train_count=info["steps"], outcome=g.sim.result.outcome,
                raw_end_z_grid=g.sim.rel_pos[0], train_end_z_grid=info["z"]/20)
        reset(g, t, 3)
        edge, _, u, w, _ = g.step(int(A.FOCUS_POS_COARSE))
        _, _, a, b, info = t.step(int(A.FOCUS_POS_COARSE))
        assert not any((u,w,a,b)) and info["out_of_bounds"]
        stale, _, u, w, _ = g.step(int(A.FOCUS_POS_FINE))
        _, _, a, b, info = t.step(int(A.FOCUS_POS_FINE))
        assert (u,w,a,b) == (True, False, True, False)
        assert g.sim.result.outcome == "left_area" and info["left_area"]
        assert np.array_equal(edge, stale) and (g.sim.steps, info["steps"]) == (3, 2)
        report["exit"] = dict(raw_count=3, train_count=2, raw_exit_returns_previous_frame=True)
        return report
    finally:
        for env in (g, j, t):
            env.close()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks")
    rev = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    assert rev == REV
    assert not subprocess.check_output(["git", "-C", str(UP), "status", "--porcelain"])
    payload, inventory = build_cases()
    record = dict(upstream=rev, preflight_sha256=digest(Path(__file__).read_bytes()),
                  scope="Fixed fixture transitions only. No controller scores. Training exterior dummy features.",
                  inventory=inventory, checks={str(cap): check(cap) for cap in (25, 50)})
    outputs = {"starts.csv": payload, "preflight.json": (json.dumps(record, indent=2, sort_keys=True)+"\n").encode()}
    for name, content in outputs.items():
        target = HERE / name
        if target.exists() and target.read_bytes() != content:
            raise RuntimeError(f"Existing output differs. Use a new folder for {name}")
    for name, content in outputs.items():
        if not (HERE / name).exists():
            (HERE / name).write_bytes(content)
    print(json.dumps({k:v for k,v in inventory.items() if k != "label_sha256"}, indent=2))
    print(json.dumps(record["checks"], indent=2))


if __name__ == "__main__":
    main()

