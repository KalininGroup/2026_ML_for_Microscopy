import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from itertools import batched
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters.forward import LEVELS, PROFILES, make_pseudo, params_for
from threadpoolctl import threadpool_limits

from cascade_sol.config import SimulationConfig
from cascade_sol.data import CACHE, DATASET_REVISION
from cascade_sol.data.canonical import (
    BIAS_MV,
    FILLING,
    STM_GRID,
    canonical_pseudo_experiment,
)
from cascade_sol.data.labels import CASCADE_NAMES

LEVEL_NAMES = list(LEVELS)
_PROFILES = list(PROFILES.values())
_OFFICIAL_STRENGTH_JITTER = (0.7, 1.3)
_OFFICIAL_MAX_FILLING_GAP = 0.151
_RECORDS_PER_TASK = 500
_RECORD = np.dtype(
    [
        ("map", np.float16, (len(BIAS_MV), len(FILLING))),
        ("cascade", np.int64),
        ("level", np.int64),
    ]
)

_load_theory = cache(ch.load_theory)


def load_or_simulate(config: SimulationConfig) -> np.ndarray:
    file = CACHE / f"maps-{_code_fingerprint()}-seed{config.seed}-{config.count}.npy"
    if not file.exists():
        unfinished_file = file.with_suffix(".unfinished")
        _simulate_all(config, unfinished_file)
        unfinished_file.rename(file)
    return np.load(file, mmap_mode="r")


def simulate_record(seed: int, index: int) -> tuple[np.ndarray, int, int]:
    random = np.random.default_rng([seed, index])
    cascade = int(random.integers(len(CASCADE_NAMES)))
    level = index % len(LEVEL_NAMES)
    profile = index // len(LEVEL_NAMES) % len(_PROFILES)

    distortions = params_for(
        _PROFILES[profile],
        LEVELS[LEVEL_NAMES[level]],
        random,
        jitter=_OFFICIAL_STRENGTH_JITTER,
    )
    experiment = make_pseudo(
        _load_theory(CASCADE_NAMES[cascade]),
        distortions,
        STM_GRID,
        random,
        max_nu_gap=_OFFICIAL_MAX_FILLING_GAP,
    )
    return canonical_pseudo_experiment(experiment), cascade, level


def _code_fingerprint() -> str:
    simulation_code = Path(__file__).read_bytes()
    canonical_code = Path(__file__).with_name("canonical.py").read_bytes()
    content = simulation_code + canonical_code + DATASET_REVISION.encode()
    return hashlib.sha256(content).hexdigest()[:8]


def _simulate_all(config: SimulationConfig, file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    np.lib.format.open_memmap(file, "w+", _RECORD, (config.count,))
    _load_all_theories_before_workers_fork()

    use_one_blas_thread = partial(threadpool_limits, limits=1)
    with ProcessPoolExecutor(initializer=use_one_blas_thread) as workers:
        simulate_task = partial(_simulate_task, file, config.seed)
        list(workers.map(simulate_task, batched(range(config.count), _RECORDS_PER_TASK)))


def _load_all_theories_before_workers_fork() -> None:
    for name in CASCADE_NAMES:
        _load_theory(name)


def _simulate_task(file: Path, seed: int, indices: tuple[int, ...]) -> None:
    records = np.load(file, mmap_mode="r+")
    for index in indices:
        records[index] = simulate_record(seed, index)
