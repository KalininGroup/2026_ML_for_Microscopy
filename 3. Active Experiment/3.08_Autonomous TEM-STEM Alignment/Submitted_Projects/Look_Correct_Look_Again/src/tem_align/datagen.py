"""Labelled Ronchigram stacks for training an aberration estimator.

One sample: the corrector is put into a chosen true state, and Ronchigrams are recorded at a
few defocus offsets around it. The label is the true state at offset 0 (10 numbers, knob
units). The true state is reached through the knobs: ``knob = wanted - hidden``, with the
hidden misalignment taken from ``reveal()``. That is the answer key, used here only to build
training data, as the challenge README allows ("generate unlimited training data with
tem.challenge(id, seed) and tem.reveal()"). The label is computed from the knobs as the
simulator reports them back, so rounding or clamping inside the simulator cannot corrupt it.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tem_align import provenance, simulator
from tem_align.aberrations import FOLD, Aberrations, sample_prior, to_vector
from tem_align.config import Config

TASK = "corrector-ronch"


@dataclass(frozen=True)
class DatagenConfig:
    """What one data set contains. ``seed_start`` must lie outside dev and hold-out seeds."""

    seed_start: int = 100_000
    samples: int = 1_000
    offsets_nm: tuple[float, ...] = (0.0, -20.0, 20.0, -60.0, 60.0)
    scale_min: float = 0.002  # smallest residual, as a fraction of a prior draw
    scale_max: float = 1.2
    prior_fraction: float = 0.1  # share of samples drawn at full scale (the episode start)

    def __post_init__(self) -> None:
        if self.offsets_nm[0] != 0.0:
            raise ValueError("the first offset must be 0: the label is the state at offset 0")
        if not 0 < self.scale_min < self.scale_max:
            raise ValueError("need 0 < scale_min < scale_max")


def sample_state(rng: np.random.Generator, dg: DatagenConfig) -> Aberrations:
    """A true state to visit: a prior draw with every term scaled on its own.

    The scales are log-uniform so that states close to the solution, where the score is
    decided (scripts/oracle_tolerance.py), are as common as states far from it. Terms are scaled
    independently because the residual after a correction is not a shrunken copy of the start.
    """
    draw = sample_prior(rng).as_array()
    if rng.random() < dg.prior_fraction:
        return Aberrations.from_array(draw)
    scale = np.exp(rng.uniform(np.log(dg.scale_min), np.log(dg.scale_max), size=6))
    per_value = np.array([scale[0], scale[1], *np.repeat(scale[2:], 2)])
    return Aberrations.from_array(draw * per_value)


def read_knobs(microscope: Any) -> Aberrations:
    """The knob settings as the simulator holds them (Cs excluded: see ``set_true_state``)."""
    state = microscope.state()
    ab = state["aberrations"]
    vec = {k: tuple(to_vector(ab[k], ab[k + "a"], n)) for k, n in FOLD.items()}
    return Aberrations(float(state["defocus_nm"]), 0.0, vec["A1"], vec["B2"], vec["A2"], vec["A3"])


def set_true_state(microscope: Any, hidden: Aberrations, wanted: Aberrations) -> Aberrations:
    """Drive the knobs so that the true optics equal ``wanted``; return what was reached.

    Needs the unsealed microscope: its ``state()["Cs_um"]`` is the true C3 (knob + hidden).
    """
    defocus, kwargs = (wanted + (-hidden)).knobs()
    microscope.set(defocus_nm=defocus)
    microscope.aberrations(**kwargs)
    knob = read_knobs(microscope)
    reached = (knob + hidden).as_array()
    reached[1] = float(microscope.state()["Cs_um"])
    return Aberrations.from_array(reached)


def record_sample(
    microscope: Any, hidden: Aberrations, wanted: Aberrations, offsets_nm: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Ronchigrams at the defocus offsets (first one at the state itself) and the label."""
    reached = set_true_state(microscope, hidden, wanted)
    base = float(microscope.state()["defocus_nm"])
    frames = []
    for offset in offsets_nm:
        if offset:
            microscope.set(defocus_nm=base + offset)
        frames.append(np.asarray(microscope.acquire().image, dtype=np.float16))
    microscope.set(defocus_nm=base)
    return np.stack(frames), reached.as_array().astype(np.float32)


def generate(microscope: Any, cfg: Config, dg: DatagenConfig) -> dict[str, np.ndarray]:
    """``dg.samples`` samples, one challenge seed each, from ``dg.seed_start`` upwards."""
    rng = np.random.default_rng(dg.seed_start)
    images, labels, hiddens, seeds = [], [], [], []
    for seed in range(dg.seed_start, dg.seed_start + dg.samples):
        microscope.set(kV=cfg.kv)
        microscope.challenge(TASK, seed=seed)
        hidden = Aberrations.from_hidden(microscope.reveal()["hidden"]["mis"])
        stack, label = record_sample(microscope, hidden, sample_state(rng, dg), dg.offsets_nm)
        microscope.end_challenge()
        images.append(stack)
        labels.append(label)
        hiddens.append(hidden.as_array().astype(np.float32))
        seeds.append(seed)
    return {
        "images": np.stack(images),
        "labels": np.stack(labels),
        "hidden": np.stack(hiddens),
        "seeds": np.asarray(seeds, dtype=np.int64),
        "offsets_nm": np.asarray(dg.offsets_nm, dtype=np.float32),
    }


def _worker(args: tuple[Config, DatagenConfig, Path]) -> tuple[str, int, float]:
    cfg, dg, path = args
    start = time.time()
    microscope = simulator.connect(cfg)
    try:
        shard = generate(microscope, cfg, dg)
    finally:
        microscope.close()
    np.savez(path, **shard)
    return str(path), dg.samples, time.time() - start


def generate_shards(
    cfg: Config, dg: DatagenConfig, out_dir: Path, shards: int, workers: int
) -> list[tuple[str, int, float]]:
    """``shards`` files of ``dg.samples`` samples each, on consecutive seed ranges."""
    forbidden = set(simulator.parse_seed_ranges(cfg))
    last = dg.seed_start + shards * dg.samples
    if forbidden & set(range(dg.seed_start, last)):
        raise ValueError("training seeds overlap the development or hold-out seeds")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(shards):
        shard_cfg = DatagenConfig(**{**asdict(dg), "seed_start": dg.seed_start + i * dg.samples})
        path = out_dir / f"shard_{i:04d}.npz"
        if not path.exists():  # a rerun continues where an interrupted one stopped
            jobs.append((cfg, shard_cfg, path))
    upstream = {"TEM-view": cfg.path("temview_root"), "kit": cfg.path("kit_root")}
    meta = provenance.collect(cfg.as_dict(), seed=dg.seed_start, upstream=upstream)
    meta["datagen"] = {**asdict(dg), "shards": shards, "seed_end_exclusive": last}
    (out_dir / "provenance.json").write_text(json.dumps(meta, indent=1))
    done = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for result in pool.imap_unordered(_worker, jobs):
            done.append(result)
            print(f"{len(done)}/{len(jobs)} {Path(result[0]).name} {result[1]} samples {result[2]:.0f}s", flush=True)
    return done


def bin_images(images: np.ndarray, factor: int) -> np.ndarray:
    """Average ``factor`` x ``factor`` pixel blocks of (..., H, W) frames; keeps the dtype."""
    *lead, h, w = images.shape
    if h % factor or w % factor:
        raise ValueError("frame size is not a multiple of the binning factor")
    blocks = images.astype(np.float32).reshape(*lead, h // factor, factor, w // factor, factor)
    return blocks.mean(axis=(-3, -1)).astype(images.dtype)


def _bin_shard(args: tuple[Path, Path, int]) -> str:
    source, target, factor = args
    with np.load(source) as shard:
        arrays = {key: shard[key] for key in shard.files}
    arrays["images"] = bin_images(arrays["images"], factor)
    arrays["bin_factor"] = np.asarray(factor)
    np.savez(target, **arrays)
    return target.name


def bin_shards(source: Path, target: Path, factor: int, workers: int) -> int:
    """A smaller copy of a data set with binned frames (labels and seeds unchanged)."""
    target.mkdir(parents=True, exist_ok=True)
    jobs = [(p, target / p.name, factor) for p in sorted(source.glob("shard_*.npz")) if not (target / p.name).exists()]
    meta = json.loads((source / "provenance.json").read_text())
    meta["binned_from"] = {"source": str(source), "factor": factor}
    (target / "provenance.json").write_text(json.dumps(meta, indent=1))
    with mp.get_context("spawn").Pool(workers) as pool:
        for _ in pool.imap_unordered(_bin_shard, jobs):
            pass
    return len(jobs)
