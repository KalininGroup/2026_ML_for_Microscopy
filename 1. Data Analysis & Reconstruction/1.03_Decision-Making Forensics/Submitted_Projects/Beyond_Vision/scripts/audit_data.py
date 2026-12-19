"""Reproducible data audit for Challenge 1.3 (Decision-Making Forensics).

Reproduces sections 1-5, 6.1 and 6.2 of docs/DATA_AUDIT.md. The session-scratch
diagnostics of section 6.3 are NOT reproduced here; where still needed they were
re-implemented in scripts/run_scan.py and scripts/run_per_trace.py.

Usage:
    python scripts/audit_data.py [--data data] [--out reports/data_audit_summary.json]

Integrity rules enforced here (see docs/RESEARCH_PLAN.md, section 6):
  * Raw files are opened read-only and never modified.
  * Pickles are loaded through an allow-list unpickler that only permits numpy
    array reconstruction; that allow-list is the actual safeguard. The static
    opcode scan before it is a readable heuristic, not a general safety proof.
    Only the trusted, hash-verified official files are ever opened.
  * Label-dependent diagnostics use DEV steps of candidate-set A only.

History and current restriction (review round 3, R3-02):
  * The version of this script that produced reports/data_audit_summary.json on
    2026-12-15 also ran two boolean consistency checks over EVERY step of EVERY
    trace: "selected_patch equals patches[selected_candidate]" and "the recorded
    position equals the recovered position of the selected candidate". Those
    checks touched the protected fields of the LOCKED steps and of gpt2 before
    the freeze guards existed; they output one boolean per trace / collection.
    That run is historical evidence and is not repeated.
  * From this version on, `restrict` deletes selected_candidate, selected_patch,
    position and score from every step of gpt2 and from steps 70-99 of every
    other trace immediately after loading, so no check below can touch them;
    the two consistency checks cover the remaining steps only. Unpickling still
    brings the whole file into memory before the deletion: this is a logical
    restriction, like dmf.dataset.load_choices, not isolation.
  * The script refuses to overwrite an existing summary file.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import pickle
import pickletools

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

DEV_STEPS = range(0, 70)        # development steps (pre-registered 2026-12-15)
LOCKED_STEPS = range(70, 100)   # never used for label-dependent diagnostics here
PATCH = 20
HALF = PATCH // 2
CHANNELS = ["Height", "Amplitude1", "Amplitude2", "Phase1", "Phase2", "Frequency"]
PATCH_CHANNEL = 2               # Amplitude2 (verified below)
ALLOWED_GLOBALS = {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that refuses everything except numpy array reconstruction."""

    def find_class(self, module, name):
        if (module, name) in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def static_globals(raw: bytes) -> set:
    """Globals a pickle would import, found without executing it."""
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(raw):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            strings.append(arg)
        elif op.name == "GLOBAL":
            found.add(tuple(arg.split(" ", 1)))
        elif op.name == "STACK_GLOBAL":
            found.add((strings[-2], strings[-1]))
    return found


def load_trace(path: str) -> dict:
    with open(path, "rb") as fh:
        return RestrictedUnpickler(fh).load()


PROTECTED_FIELDS = ("selected_candidate", "selected_patch", "position", "score")
PROTECTED_TRACES = ("gpt2",)


def restrict(name: str, raw: dict) -> tuple[dict, set]:
    """Drop the protected fields of protected steps. Returns (trace, field-name sets seen before dropping)."""
    fieldsets = {tuple(sorted(s.keys())) for s in raw.values()}
    out = {}
    for t, s in raw.items():
        protected = name in PROTECTED_TRACES or t in LOCKED_STEPS
        out[t] = {k: v for k, v in s.items() if not (protected and k in PROTECTED_FIELDS)}
    return out, fieldsets


def trace_name(path: str) -> str:
    return os.path.basename(path).replace("_decision_trace_", "").replace(".pkl", "")


def load_patch_image(data_dir: str) -> tuple[np.ndarray, dict]:
    """Return the min-max normalised, transposed Amplitude2 image and metadata."""
    from igor2 import binarywave

    wave = binarywave.load(os.path.join(data_dir, "scan_main_0000.ibw"))["wave"]
    stack = np.moveaxis(np.array(wave["wData"]), -1, 0)          # (6, 256, 256)
    note = wave.get("note", b"")
    note = note.decode("latin1") if isinstance(note, bytes) else str(note)
    meta = {}
    for line in note.replace("\r", "\n").split("\n"):
        key, _, val = line.partition(":")
        if key in ("ScanSize", "ScanRate", "ScanAngle", "ImagingMode", "DualACMode", "Date"):
            meta.setdefault(key, val.strip())
    chan = stack[PATCH_CHANNEL].T
    img = ((chan - chan.min()) / (chan.max() - chan.min())).astype(np.float32)
    return img, {"shape": list(stack.shape), "note": meta}


def recover_positions(patches: np.ndarray, img: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact-match every candidate patch to its (x, y) centre in the image."""
    windows = np.lib.stride_tricks.sliding_window_view(img, (PATCH, PATCH))
    index = {}
    for r in range(windows.shape[0]):
        for c in range(windows.shape[1]):
            index.setdefault(windows[r, c].tobytes(), []).append((c + HALF, r + HALF))
    pos = np.full(patches.shape[:2] + (2,), -1, dtype=int)
    unresolved = 0
    for i, step in enumerate(patches):
        for j, patch in enumerate(step):
            hits = index.get(np.ascontiguousarray(patch).tobytes())
            if hits is None or len(hits) != 1:
                unresolved += 1
            else:
                pos[i, j] = hits[0]
    return pos, unresolved


def basic_features(patches: np.ndarray) -> dict:
    """A deliberately tiny feature set, used only for audit-level diagnostics."""
    p = patches.astype(float)
    lap = np.array([[ndi.laplace(x) for x in step] for step in p])[:, :, 1:-1, 1:-1]

    def entropy(x):
        h = np.histogram(x, bins=16, range=(0, 1))[0] / x.size
        h = h[h > 0]
        return float(-(h * np.log(h)).sum())

    return {
        "mean": p.mean((2, 3)),
        "std": p.std((2, 3)),
        "laplacian_var": lap.var((2, 3)),
        "entropy": np.array([[entropy(x) for x in step] for step in p]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/data_audit_summary.json")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists and is kept as the record of the 2026-12-15 audit; give another --out")
    summary: dict = {"dev_steps": [DEV_STEPS.start, DEV_STEPS.stop],
                     "label_fields_checked_on": "steps 0-69 of the nine set-A traces only (see module docstring)"}

    # 1. Inventory -----------------------------------------------------------
    files = sorted(f for f in glob.glob(os.path.join(args.data, "*")) if os.path.isfile(f))
    summary["inventory"] = {
        os.path.basename(f): {
            "bytes": os.path.getsize(f),
            "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(),
        }
        for f in files
    }
    pkls = [f for f in files if f.endswith(".pkl")]
    print(f"[1] {len(files)} data files, {len(pkls)} traces")
    missing = [n for n in ("simulated_decision_trace_7.pkl",) if n not in summary["inventory"]]
    print(f"    referenced by the starter notebook but absent: {missing}")
    summary["missing_referenced_files"] = missing

    # 2. Static pickle scan, then restricted load -----------------------------
    globs = set()
    for f in pkls:
        globs |= static_globals(open(f, "rb").read())
    assert globs <= ALLOWED_GLOBALS | {("ndarray", "dtype")}, globs
    print(f"[2] pickle globals (static scan): {sorted(globs)}")
    traces, fieldsets = {}, {}
    for f in pkls:
        raw = load_trace(f)
        assert sorted(raw) == list(range(100)), f"{f}: step keys are not exactly 0..99"
        # Re-key in ascending numeric order so that no later loop depends on the
        # insertion order stored in the pickle; protected fields are dropped here.
        traces[trace_name(f)], fieldsets[trace_name(f)] = restrict(trace_name(f), {t: raw[t] for t in range(100)})
        del raw

    # 3. Schema ---------------------------------------------------------------
    schema = {}
    for name, tr in traces.items():
        keysets = fieldsets[name]
        open_steps = [s for s in tr.values() if "selected_candidate" in s]
        arr = np.array([s["patches"] for s in tr.values()])
        assert arr.shape == (100, PATCH, PATCH, PATCH) and np.isfinite(arr).all(), name
        scores = sorted({s["score"] for s in tr.values() if "score" in s})
        schema[name] = {
            "steps": len(tr),
            "step_keys_contiguous": sorted(tr.keys()) == list(range(len(tr))),
            "fields": sorted(next(iter(keysets))),
            "uniform_schema": len(keysets) == 1,
            "patches_shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "value_range": [float(arr.min()), float(arr.max())],
            "nan": int(np.isnan(arr).sum()),
            "label_fields_checked_on_steps": len(open_steps),
            "selected_patch_consistent": all(
                np.array_equal(s["selected_patch"], s["patches"][s["selected_candidate"]])
                for s in open_steps
            ) if open_steps else None,
            "distinct_scores": scores,
        }
        print(f"[3] {name:>11}: {schema[name]['patches_shape']} {schema[name]['dtype']} "
              f"fields={schema[name]['fields']} scores={scores} "
              f"consistent={schema[name]['selected_patch_consistent']}")
    summary["schema"] = schema

    # 4. Candidate-set identity across traces ---------------------------------
    stacks = {n: np.array([s["patches"] for s in tr.values()]) for n, tr in traces.items()}
    groups: list[list[str]] = []
    for name in stacks:
        for g in groups:
            if np.array_equal(stacks[g[0]], stacks[name]):
                g.append(name)
                break
        else:
            groups.append([name])
    print(f"[4] distinct candidate-set collections: {groups}")
    summary["candidate_set_groups"] = groups
    set_a = next(g for g in groups if "gpt0" in g)
    set_b = next(g for g in groups if "gpt2" in g)

    # 5. Link patches to the AFM image ----------------------------------------
    img, img_meta = load_patch_image(args.data)
    summary["image"] = img_meta
    print(f"[5] image stack {img_meta['shape']}, metadata {img_meta['note']}")
    geometry = {}
    positions = {}
    for label, ref in (("A", set_a[0]), ("B", set_b[0])):
        pos, unresolved = recover_positions(stacks[ref], img)
        positions[label] = pos
        sel_ok = all(
            tuple(pos[i, s["selected_candidate"]]) == tuple(s["position"])
            for name in (set_a if label == "A" else set_b)
            for i, s in traces[name].items() if "selected_candidate" in s
        ) if label == "A" else None
        flat = pos.reshape(-1, 2)
        cheb = [np.abs(p[:, None] - p[None]).max(-1)[np.triu_indices(PATCH, 1)] for p in pos]
        cover = np.zeros(img.shape, int)
        for x, y in flat:
            cover[y - HALF:y + HALF, x - HALF:x + HALF] += 1
        geometry[label] = {
            "unresolved_patches": unresolved,
            "recorded_position_matches": sel_ok,
            "xy_range": [int(flat.min()), int(flat.max())],
            "unique_positions": len({tuple(p) for p in flat}),
            "within_step_duplicates": int(sum(PATCH - len({tuple(q) for q in p}) for p in pos)),
            "frac_overlapping_pairs_within_step": float(np.mean([(c < PATCH).mean() for c in cheb])),
            "mean_pixel_coverage": float(cover.mean()),
            "frac_pixels_never_covered": float((cover == 0).mean()),
        }
        print(f"    set {label}: {geometry[label]}")
    a_pos = np.array(sorted({tuple(p) for p in positions["A"].reshape(-1, 2)}))
    b_pos = positions["B"].reshape(-1, 2)
    nearest = np.abs(b_pos[:, None] - a_pos[None]).max(-1).min(1)
    geometry["B_vs_A"] = {
        "shared_exact_positions": int((nearest == 0).sum()),
        "frac_B_within_5px_of_an_A_candidate": float((nearest <= 5).mean()),
        "median_chebyshev_to_nearest_A": float(np.median(nearest)),
    }
    print(f"    B vs A: {geometry['B_vs_A']}")

    def proximity(test_pos, train_pos):
        train = np.array(sorted({tuple(p) for p in train_pos.reshape(-1, 2)}))
        d = np.abs(test_pos.reshape(-1, 2)[:, None] - train[None]).max(-1).min(1)
        return {"frac_within_5px": float((d <= 5).mean()), "frac_overlapping": float((d < PATCH).mean()),
                "median_chebyshev": float(np.median(d))}

    lo, hi = DEV_STEPS.stop, LOCKED_STEPS.stop
    geometry["proximity_to_A_DEV_candidates"] = {
        "A_LOCKED": proximity(positions["A"][lo:hi], positions["A"][:lo]),
        "B_DEV": proximity(positions["B"][:lo], positions["A"][:lo]),
        "B_LOCKED": proximity(positions["B"][lo:hi], positions["A"][:lo]),
    }
    print(f"    proximity of evaluation candidates to set-A DEV (training) candidates: "
          f"{geometry['proximity_to_A_DEV_candidates']}")
    summary["geometry"] = geometry

    # 6. DEV-only label diagnostics (set A traces only; gpt2 is not touched) ---
    dev = np.array(DEV_STEPS)
    sel = {n: np.array([traces[n][i]["selected_candidate"] for i in dev]) for n in set_a}
    agree = {a: {b: int((sel[a] == sel[b]).sum()) for b in set_a} for a in set_a}
    print(f"[6] pairwise agreement on {len(dev)} DEV steps (chance = {len(dev) / PATCH:.1f}):")
    print("    " + " " * 11 + " ".join(f"{n[-5:]:>5}" for n in set_a))
    for a in set_a:
        print(f"    {a:>11} " + " ".join(f"{agree[a][b]:>5}" for b in set_a))
    summary["dev_agreement"] = agree

    feats = basic_features(stacks[set_a[0]])
    scan = {}
    print("    single-feature scan on DEV: mean within-set rank of the chosen patch "
          "(0.5 = chance) and top-1 accuracy of argmax / argmin")
    for name in set_a:
        scan[name] = {}
        cells = []
        for fname, values in feats.items():
            v = values[dev]
            rank = ((stats.rankdata(v, axis=1) - 1) / (PATCH - 1))[np.arange(len(dev)), sel[name]]
            row = {
                "mean_rank": float(rank.mean()),
                "acc_argmax": float((v.argmax(1) == sel[name]).mean()),
                "acc_argmin": float((v.argmin(1) == sel[name]).mean()),
            }
            scan[name][fname] = row
            cells.append(f"{fname}: r={row['mean_rank']:.2f} "
                         f"max={row['acc_argmax']:.0%} min={row['acc_argmin']:.0%}")
        print(f"    {name:>11} | " + " | ".join(cells))
    summary["dev_single_feature_scan"] = scan

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"summary written to {args.out}")


if __name__ == "__main__":
    main()
