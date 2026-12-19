"""E8: a seed ensemble of the segmenter, run through the existing E3 and E4 code (post hoc
extension; the specification is logs/e8_choices_before_run.md, fixed before any ensemble
existed, including its addendum for the variant E8b).

    python -m ours.ensemble build --members 0 1 2 --out cache/probs_ens/s012 [--check-only]
    python -m ours.ensemble e3 --ensemble cache/probs_ens/s012 --seed-features \\
        --out results/e8_ensemble/e3
    python -m ours.ensemble e4 --ensemble cache/probs_ens/s012 \\
        --risk-models results/e8_ensemble/e3/risk_models.json --out results/e8_ensemble/e4 \\
        --baseline-dirs results/public results/public_otsu [--arm bse_low bse_high]
    python -m ours.ensemble e3 --ensemble cache/probs_ens/s012 --fixed-model seed_frac_spread \\
        --out results/e8b_fixed/e3                                        (E8b: no selection)

build. For each of the six folds (outer_S and inner_S for every specimen S), region and view,
the ensemble map is the mean of the members' cached maps (<source>/<fold>/seed<k>, written by
ours.predict as float16, each already the mean over 8 test-time transforms): summed in
float64 and rounded once to float16, the members' own dtype, which
ours.evaluate.load_checked_map requires. It is written to <out>/<fold>/seed<code>/ in the
layout of ours.predict (meta.json last in each fold), and <out>/ensemble.json is written after
the last fold; its presence marks a complete build. Every member cache is checked before
anything is written (folder, all maps and meta.json present, meta.json as E1-E3 check it,
8 member_fraction_p50 values per map) and every map again when it is read (float16, crop
shape, values in [0, 1], fraction equal to its meta.json); a missing or incomplete member
stops the build with a list of what is missing. --check-only runs the first check only.

Seed code. The existing readers find a cache by an integer seed (<fold>/seed<k>, meta.json
"seed" equal to k), so an ensemble gets one: "9" followed by its member digits (members 0, 1,
2 -> 9012; 0, 1 -> 901; 0 alone -> 90). It is the outer and the inner seed of every E8 run and
appears as "seed" in the output files; it cannot coincide with a training seed (0-9).

meta.json entry of an ensemble map, beside the keys ours.predict writes (fraction_p40/50/60
are mean(p > t) of the stored float16 ensemble map, computed as ours.predict computes them):
  member_fraction_p50          element-wise mean over the members of their 8 per-transform
                               fractions; kept so that ours.evaluate.check_e3_entries accepts
                               the entry; E8 does not use it
  member_fraction_p50_by_seed  each member's own 8 values, in member order
  seed_fraction_p50            each member's fraction mean(p > 0.5) of its own map
  seed_pairs, seed_pair_dice   the member pairs (itertools.combinations order) and the Dice
                               overlap of their masks p > 0.5 (1 if both masks are empty)
  member_map_sha256            sha256 of each member's .npy file
meta.json["ensemble"] records the members, the code, each member cache's meta.json sha256
and checkpoint, and these rules; "checkpoint" and "checkpoint_sha256" are the members' lists.

Features (specification). Fraction, fusion and the four map features are computed on the
ensemble maps by the unchanged code. tta_spread of the ensemble = mean over the members of
the per-member tta_spread (ours.reliability.tta_spread on each member's own 8 values, which
already averages over the state's views). With --seed-features two selectable features are
added after the existing seven, so they come last in the fixed tie order:
  seed_frac_spread  population std (the tta_spread convention) over the members of
                    seed_fraction_p50 of a view, averaged over the state's views
  seed_pair_dice    mean over the member pairs of seed_pair_dice of a view, averaged over the
                    state's views
With --fixed-model F (E8b) selection is switched off: at every fold and state the chosen
model is the ridge on F alone, fitted on the fold's 8 calibration rows with the same ridge
form; no candidate search decides and no fallback applies.

How the existing code is extended without editing it. e3 and e4 call ours.evaluate.run_e3
and ours.policy.run_e4 unchanged inside e8_scope(), a context manager that replaces a few
module attributes and restores the originals on exit, also after an error. The existing
functions look these names up when they run, so the replacements take effect there:
  always             ours.reliability.tta_spread -> the ensemble definition above (with one
                     member it returns exactly that member's value)
  --seed-features    ours.reliability.FEATURES -> the seven features, then the two seed
                     features; ours.reliability.state_features -> the original plus the two
                     seed features; ours.evaluate.E3_CAL_FIELDS, E3_PREDICTION_FIELDS,
                     E3_HELDOUT_FIELDS and ours.policy.DECISION_FIELDS -> the same columns
                     with the seed features (and their extrapolated_ flags) inserted after
                     disagree_pixels
  --fixed-model F    ours.reliability.select_model -> scores every candidate as before
                     (written for information) but returns the ridge on F
Before replacing anything e8_scope checks that every one of these names still holds its
original object, so a scope cannot be nested or left behind. Nothing else changes: candidate
set, selection rule, ridge, fallbacks, ties, tolerance, budgets, controls, label guards, the
one-shot --out check and the pre-score hashes are those of the existing code. Each run adds an
"e8" block to summary.json (members, code, the note "post hoc extension, see
logs/e8_choices_before_run.md", the sha256 of this file and of the modules it uses) and a
note under the title of the table. e4 also refuses a non-empty --out, and risk models that
were not fitted on this ensemble's inner caches; it turns the seed features on exactly when
the risk models' feature list contains them.

numpy, scipy, OpenCV and matplotlib only (through the existing modules); never imports torch.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from reliable_sem.core import Dataset

from . import evaluate, fuse, policy
from . import reliability as rel
from .common import (
    REPO_ROOT,
    SETTINGS,
    VIEWS,
    atomic_write_bytes,
    atomic_write_json,
    cache_dir,
    code_sha256,
    index_sha256,
    now_stamps,
    resolve_fold,
    sha256_file,
)

NOTE = "post hoc extension, see logs/e8_choices_before_run.md"
SPEC_PATH = REPO_ROOT / "logs" / "e8_choices_before_run.md"
ENSEMBLE_FILE = "ensemble.json"
BASE_FEATURES = tuple(rel.FEATURES)
SEED_FEATURES = ("seed_frac_spread", "seed_pair_dice")  # last in the fixed order, as listed in the specification
E8_FEATURES = BASE_FEATURES + SEED_FEATURES
THRESHOLDS = (0.4, 0.5, 0.6)  # fraction_p40/50/60, as ours.predict
E8_STATES = ("bse_low", "bse_low+se_low", "bse_low+se_low+bse_high", "bse_low+bse_high")
MODULES_USED = ("ensemble.py", "evaluate.py", "policy.py", "reliability.py", "fuse.py", "common.py")
DISK_MARGIN = 200 * 2**20  # bytes kept free beyond the ensemble cache itself
CODE_RULE = "seed code = int('9' + member digits): members 0, 1, 2 -> 9012; 0, 1 -> 901; 0 -> 90"
MAP_RULE = ("ensemble map = mean of the members' cached float16 maps (each the mean over 8 test-time "
            "transforms), summed in float64 and rounded once to float16, the members' dtype")
TTA_NOTE = ("tta_spread of the ensemble = mean over the members of the per-member tta_spread "
            "(ours.reliability.tta_spread on member_fraction_p50_by_seed); member_fraction_p50 (the "
            "element-wise mean over the members) is not used")
SEED_FEATURE_NOTES = {
    "seed_frac_spread": "population std over the members of the member's own fraction mean(p > 0.5) of a view "
                        "(seed_fraction_p50), averaged over the state's views",
    "seed_pair_dice": "mean over the member pairs of the Dice overlap of their masks p > 0.5 of a view "
                      "(seed_pair_dice; 1 if both masks are empty), averaged over the state's views",
}
ENTRY_NOTE = ("member_fraction_p50: element-wise mean over the members of their 8 per-transform fractions (for "
              "ours.evaluate.check_e3_entries; not used by E8); member_fraction_p50_by_seed: each member's 8 values; "
              "seed_fraction_p50: each member's mean(p > 0.5) of its own map; seed_pairs / seed_pair_dice: member "
              "pairs and the Dice overlap of their masks p > 0.5 (1 if both are empty); member_map_sha256: sha256 "
              "of each member's .npy file")
EXTENSION_NOTE = (
    "ours.evaluate.run_e3 and ours.policy.run_e4 ran unchanged inside ours.ensemble.e8_scope, which replaced "
    "ours.reliability.tta_spread by the ensemble definition and, with seed features, ours.reliability.FEATURES "
    "(the seven E3 features, then seed_frac_spread and seed_pair_dice), ours.reliability.state_features (the "
    "original plus the two seed features), the CSV column lists of ours.evaluate (E3_CAL_FIELDS, "
    "E3_PREDICTION_FIELDS, E3_HELDOUT_FIELDS) and ours.policy (DECISION_FIELDS), and with a fixed model "
    "ours.reliability.select_model; all were restored afterwards")


# ----------------------------------------------------------------- members


def check_members(members) -> tuple:
    """Member seeds, sorted: at least one, distinct, each a single digit (for the code)."""
    try:
        m = tuple(int(x) for x in members)
    except (TypeError, ValueError):
        raise SystemExit(f"--members: integers expected, got {members}")
    if not m or len(set(m)) != len(m) or any(not 0 <= x <= 9 for x in m):
        raise SystemExit(f"--members: need distinct training seeds 0-9, got {list(members)}")
    return tuple(sorted(m))


def seed_code(members) -> int:
    return int("9" + "".join(str(m) for m in check_members(members)))


def member_pairs(n: int) -> list[tuple[int, int]]:
    return list(itertools.combinations(range(n), 2))


# --------------------------------------------------------------- features


def ensemble_map(maps) -> np.ndarray:
    """Mean of the members' float16 maps: float64 sum, divided once, rounded to float16."""
    maps = list(maps)
    if not maps or any(np.asarray(m).dtype != np.float16 for m in maps):
        raise ValueError("ensemble_map needs one or more float16 maps")
    total = np.zeros(np.shape(maps[0]), dtype=np.float64)
    for m in maps:
        if np.shape(m) != total.shape:
            raise ValueError(f"member maps differ in shape: {np.shape(m)} != {total.shape}")
        total += np.asarray(m, dtype=np.float64)
    return (total / len(maps)).astype(np.float16)


def dice(a, b) -> float:
    """2 |a & b| / (|a| + |b|) of two masks; 1 if both are empty."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"masks differ in shape: {a.shape} != {b.shape}")
    total = np.count_nonzero(a) + np.count_nonzero(b)
    return 1.0 if total == 0 else float(2 * np.count_nonzero(a & b) / total)


def seed_frac_spread(entries, views) -> float:
    """Population std of a view's seed_fraction_p50 values, averaged over the views."""
    spreads = []
    for v in views:
        f = np.asarray(entries[v]["seed_fraction_p50"], dtype=np.float64)
        if f.ndim != 1 or f.size < 2:
            raise ValueError(f"{v}: seed_frac_spread needs the fractions of at least 2 members, got {f.tolist()}")
        spreads.append(f.std())
    return float(np.mean(spreads))


def seed_pair_dice(entries, views) -> float:
    """Mean over the member pairs of a view's seed_pair_dice values, averaged over the views."""
    values = []
    for v in views:
        d = np.asarray(entries[v]["seed_pair_dice"], dtype=np.float64)
        if d.ndim != 1 or d.size < 1:
            raise ValueError(f"{v}: seed_pair_dice needs at least one member pair, got {d.tolist()}")
        values.append(d.mean())
    return float(np.mean(values))


def seed_features(entries, views) -> dict:
    return {"seed_frac_spread": seed_frac_spread(entries, views), "seed_pair_dice": seed_pair_dice(entries, views)}


# the originals, taken when this module is first imported (nothing replaces them before)
_ORIGINAL = {
    (rel, "tta_spread"): rel.tta_spread,
    (rel, "state_features"): rel.state_features,
    (rel, "select_model"): rel.select_model,
    (rel, "FEATURES"): rel.FEATURES,
    (evaluate, "E3_CAL_FIELDS"): evaluate.E3_CAL_FIELDS,
    (evaluate, "E3_PREDICTION_FIELDS"): evaluate.E3_PREDICTION_FIELDS,
    (evaluate, "E3_HELDOUT_FIELDS"): evaluate.E3_HELDOUT_FIELDS,
    (policy, "DECISION_FIELDS"): policy.DECISION_FIELDS,
}
_TTA_SPREAD = rel.tta_spread
_STATE_FEATURES = rel.state_features


def ensemble_tta_spread(entries, views) -> float:
    """Mean over the members of ours.reliability.tta_spread on each member's own 8 values
    (member_fraction_p50_by_seed); one member gives exactly that member's value."""
    views = list(views)
    by_seed = {v: entries[v].get("member_fraction_p50_by_seed") for v in views}
    if any(not isinstance(x, list) or not x for x in by_seed.values()):
        raise ValueError(f"no member_fraction_p50_by_seed for {views}: not an ensemble cache entry "
                         "(built by python -m ours.ensemble build)")
    sizes = {len(x) for x in by_seed.values()}
    if len(sizes) != 1:
        raise ValueError(f"member_fraction_p50_by_seed has different member counts over {views}: {sorted(sizes)}")
    per_member = [_TTA_SPREAD({v: {"member_fraction_p50": by_seed[v][k]} for v in views}, views)
                  for k in range(sizes.pop())]
    return float(np.mean(per_member))


def state_features_with_seed(maps, entries, state, threshold: float = fuse.THRESHOLD) -> rel.StateEstimate:
    """ours.reliability.state_features, plus seed_frac_spread and seed_pair_dice of the state."""
    est = _STATE_FEATURES(maps, entries, state, threshold)
    return dataclasses.replace(est, features={**est.features, **seed_features(entries, est.state)})


def fixed_selection(feature: str):
    """A replacement for ours.reliability.select_model that always returns the ridge on one
    feature. Every candidate's leave-one-out score is still computed exactly as select_model
    computes it (it is written to risk_models.json for information); best is the candidate
    the E3 rule would have picked; fallback is the E3 fallback, never used."""

    def select_fixed(table: dict, y) -> rel.Selection:
        available = [f for f in rel.FEATURES if f in table]
        if feature not in available:
            raise ValueError(f"fixed model {feature}: not a feature of this state (available: {available})")
        errors = {c: rel.loo_errors(table, y, c) for c in [*rel.candidates(available), ()]}
        scores = {c: float(np.mean(e)) for c, e in errors.items()}
        best = rel.choose(scores, available)[1]
        reason = (f"fixed model {feature} (E8b): selection switched off, no fallback; the other candidates' "
                  "leave-one-out scores are for information only")
        return rel.Selection(rel.fit_model(table, y, (feature,)), best, rel.fallback_for(available), False,
                             reason, scores, errors)

    return select_fixed


def with_seed_columns(fields) -> tuple:
    """A CSV column list with the seed features inserted after the last E3 feature, and their
    extrapolated_ flags after the last extrapolated_ flag (as if built from E8_FEATURES)."""
    last = BASE_FEATURES[-1]
    out, inserted = [], 0
    for f in fields:
        out.append(f)
        if f == last:
            out += SEED_FEATURES
            inserted += 1
        elif f == f"extrapolated_{last}":
            out += [f"extrapolated_{x}" for x in SEED_FEATURES]
            inserted += 1
    if not inserted or len(set(out)) != len(out):
        raise ValueError(f"cannot insert the seed features into {fields}")
    return tuple(out)


@contextlib.contextmanager
def e8_scope(seed_features: bool = False, fixed_model: str | None = None):
    """The E8 extension of the existing modules for the duration of a with-block (see the
    module docstring); every replaced attribute is restored on exit, also after an error."""
    if fixed_model is not None:
        if fixed_model not in E8_FEATURES:
            raise ValueError(f"fixed model {fixed_model!r}: not one of {E8_FEATURES}")
        if fixed_model in SEED_FEATURES and not seed_features:
            raise ValueError(f"fixed model {fixed_model} needs the seed features")
    stale = [f"{m.__name__}.{n}" for (m, n), v in _ORIGINAL.items() if getattr(m, n) is not v]
    if stale:
        raise RuntimeError(f"refusing to extend: {stale} no longer hold their originals (nested or unrestored scope)")
    patches = {(rel, "tta_spread"): ensemble_tta_spread}
    if seed_features:
        patches.update({
            (rel, "FEATURES"): E8_FEATURES,
            (rel, "state_features"): state_features_with_seed,
            (evaluate, "E3_CAL_FIELDS"): with_seed_columns(evaluate.E3_CAL_FIELDS),
            (evaluate, "E3_PREDICTION_FIELDS"): with_seed_columns(evaluate.E3_PREDICTION_FIELDS),
            (evaluate, "E3_HELDOUT_FIELDS"): with_seed_columns(evaluate.E3_HELDOUT_FIELDS),
            (policy, "DECISION_FIELDS"): with_seed_columns(policy.DECISION_FIELDS),
        })
    if fixed_model is not None:
        patches[(rel, "select_model")] = fixed_selection(fixed_model)
    try:
        for (module, name), value in patches.items():
            setattr(module, name, value)
        yield
    finally:
        for (module, name) in patches:
            setattr(module, name, _ORIGINAL[module, name])


# ------------------------------------------------------------------ build


def fold_specs(dataset: Dataset) -> list:
    """outer_S for every specimen S (the starter's fold order), then inner_S."""
    specimens = [held for held, _, _ in dataset.folds()]
    return [resolve_fold(dataset, f"{kind}_{s}") for kind in ("outer", "inner") for s in specimens]


def check_member_caches(specs, source, members, index_sha: str) -> tuple[list[str], dict]:
    """Problems found and, for complete caches, (fold, member) -> (folder, meta.json, its sha256).
    Reads meta.json files and checks that the maps exist; no map is opened."""
    problems, metas = [], {}
    for spec in specs:
        for m in members:
            d = cache_dir(source, spec.fold, m)
            where = f"member seed {m}, {spec.fold}"
            if not d.is_dir():
                problems.append(f"{where}: {d} does not exist (cache not produced yet?)")
                continue
            maps = [d / f"{roi}__{v}.npy" for roi in spec.predict_rois for v in VIEWS]
            missing = [p for p in maps if not p.is_file()]
            meta_path = d / "meta.json"
            if not meta_path.is_file():
                problems.append(f"{where}: {meta_path} missing ({len(missing)} of {len(maps)} maps missing as well); "
                                "ours.predict writes meta.json last, so this cache is incomplete or still being written")
                continue
            if missing:
                problems.append(f"{where}: {len(missing)} of {len(maps)} maps missing:\n"
                                + "\n".join(f"      {p}" for p in missing))
                continue
            try:
                digest = sha256_file(meta_path)
                meta = evaluate.check_meta(meta_path, spec.fold, m, spec.train_regions, spec.predict_regions, index_sha)
                evaluate.check_e3_entries(meta, d, spec.predict_rois, VIEWS)
            except SystemExit as err:
                problems.append(f"{where}: {err}")
                continue
            except ValueError as err:  # a meta.json that is not valid JSON
                problems.append(f"{where}: {meta_path} unreadable ({err})")
                continue
            metas[spec.fold, m] = (d, meta, digest)
    return problems, metas


def existing_ancestor(path: Path) -> Path:
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path


def map_bytes(specs) -> int:
    """Size of the ensemble maps on disk: float16 crop plus the 128-byte .npy header."""
    return sum((2 * int(np.prod(r["crop_yxhw"][-2:])) + 128) * len(VIEWS) for s in specs for r in s.predict_regions)


def read_member_map(d: Path, region: dict, view: str, entries: dict, threshold: float):
    """One member map, checked by ours.evaluate.load_checked_map, with its mask and the sha256
    of the file bytes (the array read from those bytes must equal the checked array)."""
    path = d / f"{region['roi']}__{view}.npy"
    raw = path.read_bytes()
    prob, mask = evaluate.load_checked_map(d, region, view, entries, threshold)
    if not np.array_equal(np.load(io.BytesIO(raw), allow_pickle=False), prob):
        raise SystemExit(f"{path} changed while it was read; nothing more is written")
    return prob, mask, hashlib.sha256(raw).hexdigest()


def build_fold(spec, members, metas: dict, out: Path, code: int, data, index_sha: str, source) -> str:
    """Ensemble maps and meta.json (written last) of one fold; returns the sha256 of meta.json."""
    threshold = SETTINGS["threshold"]
    t0 = time.perf_counter()
    for m in members:  # a member cache rewritten since it was checked is refused
        d, _, digest = metas[spec.fold, m]
        if sha256_file(d / "meta.json") != digest:
            raise SystemExit(f"{d / 'meta.json'} changed after the member caches were checked; rerun the build")
    d_out = cache_dir(out, spec.fold, code)
    d_out.mkdir(parents=True, exist_ok=True)
    pairs = member_pairs(len(members))
    entries = {}
    for region in spec.predict_regions:
        roi = region["roi"]
        for view in VIEWS:
            probs, masks, by_seed, shas = [], [], [], []
            for m in members:
                d, meta, _ = metas[spec.fold, m]
                prob, mask, sha = read_member_map(d, region, view, meta["entries"], threshold)
                probs.append(prob)
                masks.append(mask)
                by_seed.append([float(x) for x in meta["entries"][f"{roi}__{view}"]["member_fraction_p50"]])
                shas.append(sha)
            mean16 = ensemble_map(probs)
            del probs
            buf = io.BytesIO()
            np.save(buf, mean16, allow_pickle=False)
            atomic_write_bytes(d_out / f"{roi}__{view}.npy", buf.getvalue())
            stored = mean16.astype(np.float32)  # fractions from exactly what is cached, as ours.predict
            entries[f"{roi}__{view}"] = {
                "roi": roi,
                "view": view,
                "shape": list(mean16.shape),
                "member_fraction_p50": [float(x) for x in np.mean(np.asarray(by_seed, dtype=np.float64), axis=0)],
                **{f"fraction_p{int(t * 100)}": float((stored > t).mean()) for t in THRESHOLDS},
                "member_fraction_p50_by_seed": by_seed,
                "seed_fraction_p50": [float(x.mean()) for x in masks],
                "seed_pairs": [[members[a], members[b]] for a, b in pairs],
                "seed_pair_dice": [dice(masks[a], masks[b]) for a, b in pairs],
                "member_map_sha256": shas,
            }
            del masks, mean16, stored
    # the existing readers accept what was written: every map read back and checked
    evaluate.check_e3_entries({"entries": entries}, d_out, spec.predict_rois, VIEWS)
    for region in spec.predict_regions:
        for view in VIEWS:
            evaluate.load_checked_map(d_out, region, view, entries, threshold)
    first = metas[spec.fold, members[0]][1]
    member_metas = [metas[spec.fold, m] for m in members]
    meta = {
        "fold": spec.fold,
        "seed": code,
        "checkpoint": [x[1].get("checkpoint") for x in member_metas],
        "checkpoint_sha256": [x[1].get("checkpoint_sha256") for x in member_metas],
        "created": now_stamps(),
        "data": str(data),
        "data_index_sha256": index_sha,
        "predict_rois": first["predict_rois"],
        "training_rois": first["training_rois"],
        "tta": first.get("tta"),
        "normalisation": first.get("normalisation"),
        "member_fraction_note": "member_fraction_p50: element-wise mean over the ensemble members of each member's "
                                "8 per-transform fractions; E8's tta_spread uses member_fraction_p50_by_seed instead",
        "fraction_note": "fraction_p40/50/60: mean(p > t) of the cached float16 ensemble map",
        "code_sha256": code_sha256(),
        "seconds": round(time.perf_counter() - t0, 1),
        "ensemble": {
            "note": NOTE,
            "kind": "seed ensemble: mean of the members' cached probability maps",
            "members": list(members),
            "seed_code": code,
            "seed_code_rule": CODE_RULE,
            "source_cache_root": str(source),
            "member_caches": [{"seed": m, "dir": str(d), "meta_sha256": digest, "checkpoint": mm.get("checkpoint"),
                               "checkpoint_sha256": mm.get("checkpoint_sha256"), "created": mm.get("created")}
                              for m, (d, mm, digest) in zip(members, member_metas)],
            "map_rule": MAP_RULE,
            "entry_keys": ENTRY_NOTE,
            "tta_spread": TTA_NOTE,
            "ensemble_py_sha256": sha256_file(Path(__file__)),
        },
        "entries": entries,
    }
    atomic_write_json(d_out / "meta.json", meta)
    print(f"{spec.fold:22s} {len(entries)} ensemble maps in {d_out} ({meta['seconds']} s)", flush=True)
    return sha256_file(d_out / "meta.json")


def build(data, source, members, out, check_only: bool = False) -> dict | None:
    """The ensemble cache of the given members for all six folds (see the module docstring)."""
    members = check_members(members)
    code = seed_code(members)
    out = Path(out)
    if not check_only and out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"refusing to build: {out} exists and is not empty (an earlier or interrupted build? "
                         "delete the folder and rerun)")
    dataset = Dataset(data)  # index only; no image or label is read
    index_sha = index_sha256(data)
    specs = fold_specs(dataset)
    problems, metas = check_member_caches(specs, source, members, index_sha)
    if problems:
        raise SystemExit(f"member caches incomplete, nothing written (members {list(members)}, source {source}):\n  "
                         + "\n  ".join(problems))
    n_maps = sum(len(s.predict_rois) for s in specs) * len(VIEWS)
    needed = map_bytes(specs)
    if check_only:
        print(f"member caches complete: seeds {list(members)}, {len(specs)} folds, {n_maps} maps per member under "
              f"{source}; the ensemble cache would take {needed / 2**20:.0f} MiB")
        return None
    free = shutil.disk_usage(existing_ancestor(out)).free
    if free < needed + DISK_MARGIN:
        raise SystemExit(f"refusing to build: {needed / 2**20:.0f} MiB needed (+{DISK_MARGIN / 2**20:.0f} MiB margin), "
                         f"{free / 2**20:.0f} MiB free on the disk of {out}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"E8 ensemble of seeds {list(members)} (seed code {code}) from {source} -> {out}", flush=True)
    t0 = time.perf_counter()
    meta_sha = {s.fold: build_fold(s, members, metas, out, code, data, index_sha, source) for s in specs}
    doc = {
        "kind": "seed_ensemble",
        "note": NOTE,
        "members": list(members),
        "seed_code": code,
        "seed_code_rule": CODE_RULE,
        "folds": [s.fold for s in specs],
        "meta_sha256": meta_sha,
        "source_cache_root": str(source),
        "data": str(data),
        "data_index_sha256": index_sha,
        "n_maps": n_maps,
        "map_bytes": needed,
        "map_rule": MAP_RULE,
        "created": now_stamps(),
        "seconds": round(time.perf_counter() - t0, 1),
        "ensemble_py_sha256": sha256_file(Path(__file__)),
        "specification": specification(),
    }
    atomic_write_json(out / ENSEMBLE_FILE, doc)  # last: marks the build complete
    print(f"wrote {n_maps} maps ({needed / 2**20:.0f} MiB) and {out / ENSEMBLE_FILE} in {doc['seconds']} s")
    return doc


# --------------------------------------------------------------- ensembles


@dataclasses.dataclass(frozen=True)
class Ensemble:
    root: str  # as given (recorded in the outputs)
    members: tuple
    code: int
    doc_sha256: str
    metas: dict  # fold -> meta.json


def unit_values(xs, n: int) -> bool:
    """A list of n numbers in [0, 1]."""
    return isinstance(xs, list) and len(xs) == n and all(isinstance(x, (int, float)) and 0 <= x <= 1 for x in xs)


def entry_problems(meta: dict, rois, members) -> list[str]:
    pairs = [[members[a], members[b]] for a, b in member_pairs(len(members))]
    out = []
    for roi in rois:
        for view in VIEWS:
            key = f"{roi}__{view}"
            e = meta.get("entries", {}).get(key, {})
            by_seed = e.get("member_fraction_p50_by_seed")
            if not (isinstance(by_seed, list) and len(by_seed) == len(members)
                    and all(unit_values(x, rel.N_TTA) for x in by_seed)):
                out.append(f"{key}: member_fraction_p50_by_seed is not {len(members)} lists of {rel.N_TTA} values "
                           "in [0, 1]")
            if not unit_values(e.get("seed_fraction_p50"), len(members)):
                out.append(f"{key}: seed_fraction_p50 is not {len(members)} values in [0, 1]")
            if e.get("seed_pairs") != pairs or not unit_values(e.get("seed_pair_dice"), len(pairs)):
                out.append(f"{key}: seed_pairs / seed_pair_dice do not match the members {list(members)}")
    return out


def load_ensemble(root, data) -> Ensemble:
    """A complete ensemble cache built from the same index.json, checked: ensemble.json, every
    fold's meta.json (unchanged since the build, seed = the code, members) and the ensemble
    entries E8 reads. Map files are checked again by the existing readers when they are read."""
    path = Path(root) / ENSEMBLE_FILE
    if not path.is_file():
        raise SystemExit(f"{root} is not a complete ensemble cache: {path} missing (written last by "
                         "python -m ours.ensemble build)")
    doc = json.loads(path.read_text(encoding="utf-8"))
    members = check_members(doc.get("members", []))
    code = seed_code(members)
    problems = []
    if doc.get("seed_code") != code:
        problems.append(f"seed_code {doc.get('seed_code')} != {code} for members {list(members)}")
    dataset = Dataset(data)
    if doc.get("data_index_sha256") != index_sha256(data):
        problems.append(f"built from another index.json than {Path(data) / 'index.json'}")
    specs = fold_specs(dataset)
    if sorted(doc.get("meta_sha256", {})) != sorted(s.fold for s in specs):
        problems.append(f"folds {sorted(doc.get('meta_sha256', {}))} != {sorted(s.fold for s in specs)}")
    metas = {}
    for spec in specs:
        d = cache_dir(root, spec.fold, code)
        meta_path = d / "meta.json"
        if not meta_path.is_file():
            problems.append(f"{meta_path} missing")
            continue
        if sha256_file(meta_path) != doc.get("meta_sha256", {}).get(spec.fold):
            problems.append(f"{meta_path} differs from the one written by the build (sha256 in {path})")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("seed") != code or meta.get("ensemble", {}).get("members") != list(members):
            problems.append(f"{meta_path}: seed {meta.get('seed')}, members {meta.get('ensemble', {}).get('members')}")
            continue
        problems += [f"{meta_path}: {p}" for p in entry_problems(meta, spec.predict_rois, members)]
        missing = [f"{roi}__{v}.npy" for roi in spec.predict_rois for v in VIEWS if not (d / f"{roi}__{v}.npy").is_file()]
        if missing:
            problems.append(f"{d}: {len(missing)} maps missing ({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})")
        metas[spec.fold] = meta
    if problems:
        raise SystemExit(f"ensemble cache {root} refused:\n  " + "\n  ".join(problems[:40]))
    return Ensemble(str(root), members, code, sha256_file(path), metas)


# ------------------------------------------------------------------ runs


def specification() -> dict:
    return {"path": "logs/e8_choices_before_run.md",
            "sha256": sha256_file(SPEC_PATH) if SPEC_PATH.is_file() else None}


def modules_sha256() -> dict:
    here = Path(__file__).resolve().parent
    return {name: sha256_file(here / name) for name in MODULES_USED}


def refuse_non_empty(out: Path, step: str) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"refusing to evaluate: {out} exists and is not empty (E8 {step} is a one-shot run; "
                         "give a new --out)")


def e8_block(ens: Ensemble, step: str, seed_on: bool, fixed_model: str | None, features: list, extra=None) -> dict:
    if fixed_model is None:
        selection = {"mode": "E3 rule",
                     "note": "the E3 selection rule, fallbacks and ties; seed features "
                             + ("selectable, last in the fixed order" if seed_on else "not selectable (off)")}
    else:
        selection = {"mode": "fixed", "feature": fixed_model,
                     "note": f"selection switched off (E8b, addendum of logs/e8_choices_before_run.md): at every fold "
                             f"and state the chosen model is the ridge on {fixed_model} alone, fitted on the fold's 8 "
                             "calibration rows (same ridge form); no candidate search decides and no fallback applies. "
                             "The candidates' leave-one-out scores, best_candidate, fallback and n_selectable in "
                             "risk_models.json and summary.json are for information only, and the chosen model's "
                             "leave-one-out score is not a minimum over candidates"}
    return {
        "note": NOTE,
        "variant": "E8" if fixed_model is None else f"E8b (fixed model {fixed_model})",
        "step": step,
        "members": list(ens.members),
        "seed_code": ens.code,
        "seed_code_note": f"seed {ens.code} in every file of this run (outer and inner) is the ensemble of training "
                          f"seeds {list(ens.members)}; {CODE_RULE}",
        "ensemble_cache_root": ens.root,
        "ensemble_json_sha256": ens.doc_sha256,
        "map": MAP_RULE,
        "tta_spread": TTA_NOTE,
        "seed_features": seed_on,
        "seed_feature_definitions": SEED_FEATURE_NOTES,
        "features": list(features),
        "selection": selection,
        **(extra or {}),
        "extension": EXTENSION_NOTE,
        "specification": specification(),
        "code_sha256": modules_sha256(),
    }


def table_note(block: dict) -> str:
    text = (f"E8, {NOTE}. Seed {block['seed_code']} below (outer and inner) is the ensemble of training seeds "
            f"{block['members']} (mean of their cached maps); tta_spread is the mean over the members of the "
            f"per-member value. Seed features (seed_frac_spread, seed_pair_dice): "
            + ("on, last in the fixed order." if block["seed_features"] else "off."))
    if block["selection"]["mode"] == "fixed":
        text += (f" E8b: selection switched off; the chosen model is the ridge on {block['selection']['feature']} "
                 "at every fold and state, so its leave-one-out score is not a selection minimum, and N, the best "
                 "candidate and the fallback are for information only.")
    elif block["selection"].get("fixed_model"):
        text += (f" E8b risk models: the ridge on {block['selection']['fixed_model']} at every fold and state "
                 "(no selection).")
    return text


def annotate(out: Path, summary: dict, block: dict, table: str) -> dict:
    """summary.json with the e8 block first, and the note under the table's title."""
    summary = {"e8": block, **summary}
    evaluate.write_json(out / "summary.json", summary)
    path = out / table
    first, _, rest = path.read_text(encoding="utf-8").partition("\n")
    path.write_text(f"{first}\n\n{table_note(block)}\n{rest}", encoding="utf-8")
    return summary


def run_e3(ensemble, out, data="data/processed", states=E8_STATES, seed_features: bool = False,
           fixed_model: str | None = None, prereg=evaluate.PREREG_PATH) -> dict:
    """ours.evaluate.run_e3 on the ensemble (outer and inner seed = the code) inside e8_scope."""
    states = [rel.state_name(s) for s in evaluate.parse_states(states)]
    out = Path(out)
    refuse_non_empty(out, "e3")
    if fixed_model is not None and fixed_model not in E8_FEATURES:
        raise SystemExit(f"--fixed-model: {fixed_model!r} is not one of {E8_FEATURES}")
    seed_on = bool(seed_features or fixed_model in SEED_FEATURES)
    ens = load_ensemble(ensemble, data)
    if seed_on and len(ens.members) < 2:
        raise SystemExit(f"the seed features need at least two members; {ensemble} has {list(ens.members)}")
    print(f"=== E8 ({NOTE}): ensemble of seeds {list(ens.members)}, seed code {ens.code}; seed features "
          f"{'on' if seed_on else 'off'}; selection {'fixed: ' + fixed_model if fixed_model else 'E3 rule'} ===",
          flush=True)
    with e8_scope(seed_on, fixed_model):
        summary = evaluate.run_e3(data, ensemble, [ens.code], out, ens.code, states, prereg)
        features = list(rel.FEATURES)
    return annotate(out, summary, e8_block(ens, "e3", seed_on, fixed_model, features), "table_e3.md")


def risk_models_info(ens: Ensemble, risk_models) -> tuple[bool, str | None]:
    """(seed features used, fixed-model feature or None) of risk models written by an E8 e3 run
    on this ensemble; refuses models fitted on any other inner caches."""
    path = Path(risk_models)
    if not path.is_file():
        raise SystemExit(f"refusing to run: risk models {path} not found (written by python -m ours.ensemble e3)")
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if doc.get("inner_seed") != ens.code:
        problems.append(f"inner seed {doc.get('inner_seed')}, not the ensemble's code {ens.code}")
    inner = {f: evaluate.cache_provenance(m) for f, m in ens.metas.items() if f.startswith("inner_")}
    if doc.get("inner_cache_provenance") != inner:
        problems.append("fitted on other inner caches than this ensemble's (inner_cache_provenance differs)")
    features = doc.get("features")
    if features not in (list(BASE_FEATURES), list(E8_FEATURES)):
        problems.append(f"feature list {features} is neither E3's nor E8's")
    if problems:
        raise SystemExit(f"refusing to run: {path}: " + "; ".join(problems))
    chosen = [s.get("chosen", {}) for f in doc.get("folds", {}).values() for s in f.get("states", {}).values()]
    fixed = {c.get("model", {}).get("name") for c in chosen if str(c.get("reason", "")).startswith("fixed model ")}
    fixed_model = fixed.pop() if len(fixed) == 1 and all(str(c.get("reason", "")).startswith("fixed model ")
                                                         for c in chosen) else None
    return features == list(E8_FEATURES), fixed_model


def run_e4(ensemble, risk_models, out, data="data/processed", arm=policy.DEFAULT_ARM, baseline_dirs=(),
           prereg=evaluate.PREREG_PATH) -> dict:
    """ours.policy.run_e4 on the ensemble with its E8 risk models, inside e8_scope."""
    arm = policy.parse_arm(arm)
    out = Path(out)
    refuse_non_empty(out, "e4")
    ens = load_ensemble(ensemble, data)
    seed_on, fixed_model = risk_models_info(ens, risk_models)
    print(f"=== E8 ({NOTE}): stop rule on the ensemble of seeds {list(ens.members)}, seed code {ens.code}; "
          f"arm {' -> '.join(arm)}; seed features {'on' if seed_on else 'off'}"
          f"{'; E8b risk models (fixed ' + fixed_model + ')' if fixed_model else ''} ===", flush=True)
    with e8_scope(seed_on):  # the frozen models are applied; nothing is selected or fitted here
        summary = policy.run_e4(data, ensemble, risk_models, [ens.code], out, baseline_dirs, arm, prereg)
        features = list(rel.FEATURES)
    extra = {"risk_models": {"path": str(risk_models), "sha256": sha256_file(risk_models)}}
    block = e8_block(ens, "e4", seed_on, fixed_model, features, extra)
    block["selection"] = {"mode": "frozen", "fixed_model": fixed_model,
                          "note": "the risk models of the E8 e3 run named above, applied unchanged"
                                  + (f" (E8b: the ridge on {fixed_model} at every fold and state)" if fixed_model
                                     else "")}
    return annotate(out, summary, block, "table3.md")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the ensemble cache of the member seeds for all six folds")
    b.add_argument("--members", type=int, nargs="+", required=True, help="training seeds, e.g. 0 1 2")
    b.add_argument("--out", required=True, help="new ensemble cache root, e.g. cache/probs_ens/s012")
    b.add_argument("--source", default="cache/probs", help="cache root of the members (ours.predict)")
    b.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json)")
    b.add_argument("--check-only", action="store_true", help="check the member caches, write nothing")
    e3 = sub.add_parser("e3", help="reliability check (ours.evaluate e3) on an ensemble")
    e3.add_argument("--ensemble", required=True, help="ensemble cache root written by build")
    e3.add_argument("--out", required=True)
    e3.add_argument("--seed-features", action="store_true",
                    help="add seed_frac_spread and seed_pair_dice to the selectable features")
    e3.add_argument("--fixed-model", choices=E8_FEATURES,
                    help="E8b: no selection; the risk model is the ridge on this feature at every fold and state")
    e3.add_argument("--states", nargs="+", default=list(E8_STATES), help="ordered view sets joined by '+'")
    e3.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels, images)")
    e3.add_argument("--prereg", default=str(evaluate.PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    e4 = sub.add_parser("e4", help="stop rule and controls (ours.policy) on an ensemble")
    e4.add_argument("--ensemble", required=True, help="ensemble cache root written by build")
    e4.add_argument("--risk-models", required=True, help="risk_models.json of the E8 e3 run on this ensemble")
    e4.add_argument("--out", required=True)
    e4.add_argument("--arm", nargs="+", default=list(policy.DEFAULT_ARM), help="ordered views, bse_low first")
    e4.add_argument("--baseline-dirs", nargs="*", default=[],
                    help="starter benchmark outputs (summary.json) for the block-A rows")
    e4.add_argument("--data", default="data/processed", help="standard 1024 crops (index.json, labels)")
    e4.add_argument("--prereg", default=str(evaluate.PREREG_PATH),
                    help="preregistration file that must exist (default: the repository's; for tests)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.command == "build":
        build(a.data, a.source, a.members, a.out, a.check_only)
    elif a.command == "e3":
        run_e3(a.ensemble, a.out, a.data, a.states, a.seed_features, a.fixed_model, a.prereg)
    else:
        run_e4(a.ensemble, a.risk_models, a.out, a.data, a.arm, a.baseline_dirs, a.prereg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
