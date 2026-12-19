"""Run the recorded twin and compare each ordered trajectory with frozen evidence."""

import gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .evidence import BASELINE, canonical, compare_traces
from .protocol import ASSETS, CLASSICAL_ARMS, LEARNED_ARMS, load_protocol
from .setup import verify_installed_source


def _job(job: tuple) -> Path:
    import cv2
    import numpy as np

    from . import classical, features, learned
    from .simulator import CachedRaw
    from .verification import run_verified

    dataset, volume, cap, starts, arms, margin, seed, part = job
    cv2.setNumThreads(1)
    with np.load(ASSETS / "tables" / f"{volume}.npz", allow_pickle=False) as table:
        cache = dict(zip(table["hashes"], table["feats"], strict=True))

    def feature(frame: np.ndarray) -> np.ndarray:
        key = learned.frame_id(frame)
        if key not in cache:
            cache[key] = features.features(frame)
        return cache[key]

    model = learned.load_model() if any(arm in LEARNED_ARMS for arm in arms) else None
    simulator = CachedRaw(
        dataset, volume_id=volume, open_world_margin=margin, seed=seed
    )
    with part.open("xb") as output:
        for start in starts:
            for arm in arms:
                if arm in LEARNED_ARMS:
                    result = learned.run_episode(
                        simulator, volume, start, cap, model, arm, feature, seed
                    )
                elif arm == "verified":
                    result = run_verified(simulator, volume, start, cap, feature)
                else:
                    result = classical.run_episode(simulator, volume, start, cap, arm)
                output.write(canonical(result) + b"\n")
    return part


def replay(
    dataset: Path,
    output: Path,
    volumes: list[str],
    arms: tuple[str, ...],
    stride: int,
    workers: int,
) -> int:
    verify_installed_source()
    if not BASELINE.is_file():
        raise ValueError("Mandatory paired reference is missing")
    plan = load_protocol()
    allowed = plan["evaluation_volumes"]
    if len(set(volumes)) != len(volumes) or not set(volumes) <= set(allowed):
        raise ValueError("Volumes must be unique members of official fold 0 validation")
    if len(set(arms)) != len(arms) or not set(arms) <= set(
        CLASSICAL_ARMS + LEARNED_ARMS
    ):
        raise ValueError("Unknown or duplicate arm")
    if stride < 1 or workers < 1:
        raise ValueError("Stride and worker count must be positive")
    if any(not (dataset / v).is_dir() for v in volumes):
        raise ValueError("Missing replay volume in prepared data directory")
    parts = output.with_name(output.name + ".parts")
    if output.exists():
        raise FileExistsError(output)
    parts.mkdir(parents=True)
    jobs = []
    for volume in volumes:
        for cap in plan["caps"]:
            starts = [tuple(start) for start in plan["starts"][volume][::stride]]
            for arm in arms:
                part = parts / f"{len(jobs):03d}.jsonl"
                jobs.append(
                    (
                        dataset,
                        volume,
                        cap,
                        starts,
                        (arm,),
                        plan["margin"],
                        plan["seed"],
                        part,
                    )
                )
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        gzip.open(output, "xb") as combined,
    ):
        for job, part in zip(jobs, pool.map(_job, jobs), strict=True):
            combined.write(part.read_bytes())
            part.unlink()
            print(
                f"Replay completed {job[1]}, cap {job[2]}, arm {job[4][0]} ({len(job[3])} starts)",
                flush=True,
            )
    parts.rmdir()
    return compare_traces(output, volumes, arms, stride)
