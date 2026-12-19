"""Seed lists for our own generated 3.10 scans, and the script that regenerates any scan from its entry.

    from copilot.official.datasets import label, generate
    lab = label("train", 17)          # full label in the organisers' manifest format (all parameters)
    scan = generate(lab)              # height_trace, height_retrace, ideal, true_surface, tip_radius_per_line

    conda run -n microhack python -m copilot.official.datasets                # self-check
    conda run -n microhack python -m copilot.official.datasets tune 5 out.npz # regenerate one scan to a file

A list is a rule kept in git (LISTS): entry i of a list has seed `base + i`; class, pixel size and surface kind
cycle so every 60 consecutive entries are balanced like the official splits (5 classes x 2 pixel sizes x 6
analytic kinds). To make a list longer, raise its `n`: existing entries do not change. Generation is the
organisers' simulator unchanged (bit-identical with their scans, checked in the self-check), so every PC
regenerates the same scans and nothing needs copying.

Kept away from the official data: seeds are small integers (the official ones are 64-bit draws; the self-check
asserts no collision with any train/val seed), and only analytic surfaces are used (no afMLevel or SimuScan
image, which the package does not ship anyway).
ponytail: so our lists have no DNA-like low-relief scenes (20 % of the official mix). Add a surface kind when
track B's generators exist.

Emulator location: env AUBURN_ROOT, else ../HackathonNSF_ext/auburn/src (see scoring.py).
"""
from __future__ import annotations

import sys
from dataclasses import asdict

import numpy as np

from copilot.official.scoring import AUBURN_ROOT, REPO, _setup_path, load_entries, load_scan
from copilot.official.sparse import SPARSE_KINDS, sparse_surface

# name: first seed, length, classes cycled through. Ranges are disjoint (1e6 apart).
LISTS: dict[str, dict] = {
    "train": {"base": 1_000_000, "n": 6000, "classes": (0, 1, 2, 3, 4)},
    "tune": {"base": 2_000_000, "n": 600, "classes": (0, 1, 2, 3, 4)},
    "clean_calib": {"base": 3_000_000, "n": 3000, "classes": (0,)},  # threshold calibration: clean scans only
    # sparse scenes (copilot/official/sparse.py, sample_source "sparse"): 40 consecutive entries are balanced
    "train_sparse": {"base": 4_000_000, "n": 3000, "classes": (0, 1, 2, 3, 4), "kinds": SPARSE_KINDS},
    "tune_sparse": {"base": 5_000_000, "n": 600, "classes": (0, 1, 2, 3, 4), "kinds": SPARSE_KINDS},
    "clean_sparse": {"base": 6_000_000, "n": 1500, "classes": (0,), "kinds": SPARSE_KINDS},
}
PIXEL_SIZES = (1.0, 5.0)
N = 1024


def _sim(fast: bool = True):
    """The emulator's simulator modules, with our bit-identical numba paths patched in if `fast`."""
    _setup_path()
    from simulator import surfaces, tips, twin
    if fast:
        if str(REPO / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO / "scripts"))
        import auburn_fast
        auburn_fast.patch()
    return surfaces, tips, twin


def label(name: str, i: int) -> dict:
    """Full label of entry `i` of list `name`, same keys as the organisers' manifest entries."""
    spec = LISTS[name]
    if not 0 <= i < spec["n"]:
        raise IndexError(f"list {name} has entries 0..{spec['n'] - 1}")
    surfaces, tips, twin = _sim(fast=False)
    seed = spec["base"] + i
    classes = spec["classes"]
    cls = classes[i % len(classes)]
    px = PIXEL_SIZES[(i // len(classes)) % 2]
    kinds = spec.get("kinds", surfaces.SURFACE_KINDS)
    kind = kinds[(i // (2 * len(classes))) % len(kinds)]
    _, meta = tips.sample_tip_schedule(tips.CLASSES[cls], seed=seed, pixel_size_nm=px, n_lines=N)
    return {**meta, "scan_id": f"{name}_{i:05d}", "split": name,
            "sample_source": "sparse" if kind in SPARSE_KINDS else "analytic",
            "sample_category": kind, "surface_seed": seed, "tip_seed": seed, "pixel_size_nm": px,
            "fov_nm": [N * px, N * px], "nominal_R0_nm": 2.0, "nominal_alpha_deg": 15.0, "scan_angle_deg": 0,
            "line_rate_hz": twin.sample_line_rate_hz(seed, px),
            "confounders": asdict(twin.sample_confounders(seed))}


def generate(lab: dict, *, fast: bool = True) -> dict[str, np.ndarray]:
    """Simulate the scan of a label (ours or an official analytic manifest entry), with full truth.

    Returns float32 height_trace, height_retrace, ideal (noise-free contact image), true_surface, and
    tip_radius_per_line (the scored radius, max(R, plateau radius)). The schedule can be rebuilt with
    `tips.tip_schedule(kind, onset_line, **tip_params)`.
    """
    surfaces, tips, twin = _sim(fast)
    if lab["sample_source"] not in ("analytic", "sparse"):
        raise ValueError("only analytic and our sparse surfaces can be regenerated (source images are not in "
                         "the package)")
    px = lab["pixel_size_nm"]
    make = sparse_surface if lab["sample_source"] == "sparse" else surfaces.generate_surface
    surface = make(lab["sample_category"], seed=lab["surface_seed"], pixel_size_nm=px)
    kind = tips.CLASSES[lab["degradation_class"]]
    schedule = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
    scan = twin.simulate_scan(surface, schedule, px, seed=lab["seed"], line_rate_hz=lab["line_rate_hz"],
                              confounders=twin.Confounders(**lab["confounders"]),
                              scan_angle_deg=lab.get("scan_angle_deg", 0))
    radius = np.array([max(s.radius_nm, s.plateau_radius_nm) for s in schedule], np.float32)
    return {**scan, "true_surface": surface, "tip_radius_per_line": radius}


def _self_check() -> None:
    import json
    # 1. our generation path equals the organisers': an official analytic val scan comes out bit for bit
    entry = next(e for e in load_entries("val") if e["labels"]["sample_source"] == "analytic"
                 and e["labels"]["degradation_class"] == 2)
    trace, retrace, _ = load_scan(entry)
    scan = generate(entry["labels"])
    assert np.array_equal(scan["height_trace"], trace) and np.array_equal(scan["height_retrace"], retrace)
    print(f"official {entry['scan_id']} regenerated bit for bit", flush=True)
    # 2. no seed of ours is an official seed; list ranges are disjoint
    official = {e[k] for s in ("train", "val") for e in json.loads(
        (AUBURN_ROOT / "data" / "release" / s / f"manifest_{s}.json").read_text())
        for k in ("seed", "tip_seed", "surface_seed") if k in e}
    spans = sorted((v["base"], v["base"] + v["n"]) for v in LISTS.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "seed ranges overlap"
    assert not any(lo <= s < hi for s in official for lo, hi in spans), "collision with an official seed"
    # 3. lists are balanced, deterministic, and the fast path is bit-identical to the original simulator
    labs = [label("train", i) for i in range(60)]
    combos = {(l["degradation_class"], l["pixel_size_nm"], l["sample_category"]) for l in labs}
    assert len(combos) == 60, "60 consecutive entries must cover class x pixel size x kind once each"
    assert all(103 <= l["onset_line"] <= 921 for l in labs if l["degradation_class"])
    assert {label("clean_calib", i)["degradation_class"] for i in range(20)} == {0}
    assert label("tune", 7) == label("tune", 7) and label("tune", 7)["seed"] == 2_000_007
    lab = label("tune", 3)  # double tip, 1 nm/px
    a, b = generate(lab), generate(lab, fast=False)
    assert all(np.array_equal(a[k], b[k]) for k in a), "fast and original simulator differ"
    assert a["height_trace"].shape == (N, N) and a["height_trace"].dtype == np.float32
    print(f"{lab['scan_id']} (class {lab['degradation_class']}, {lab['sample_category']}) regenerates, "
          f"fast path bit-identical")
    # 4. sparse lists: balanced over class x pixel size x kind, regenerate identically, fast path identical
    labs = [label("train_sparse", i) for i in range(40)]
    assert len({(l["degradation_class"], l["pixel_size_nm"], l["sample_category"]) for l in labs}) == 40
    assert {l["sample_source"] for l in labs} == {"sparse"} and label("train", 0)["sample_source"] == "analytic"
    lab = labs[11]
    a, b = generate(lab), generate(lab, fast=False)
    assert all(np.array_equal(a[k], b[k]) for k in a), "sparse: fast and original simulator differ"
    print(f"{lab['scan_id']} (class {lab['degradation_class']}, {lab['sample_category']}) regenerates")
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        lab = label(sys.argv[1], int(sys.argv[2]))
        np.savez_compressed(sys.argv[3], **generate(lab), label=__import__("json").dumps(lab))
        print(f"{lab['scan_id']} written to {sys.argv[3]}")
    else:
        _self_check()
