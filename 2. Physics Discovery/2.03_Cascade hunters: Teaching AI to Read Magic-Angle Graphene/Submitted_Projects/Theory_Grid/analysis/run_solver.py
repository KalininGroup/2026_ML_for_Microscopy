import os
import shutil
import subprocess
import sys
from pathlib import Path

import cascade_hunters as ch
import numpy as np
from cascade_hunters.forward import TheoryCascade
from cascade_hunters.params import write_params

from cascade_sol.data import CACHE

THETA = 1.06
W0W1 = 0.8
CHECKED_EPS = 6
FITTED_EPS = (7.4, 11.6)
DATASET_SWEEP = ["--start", "0", "--stop", "4", "--step", "0.1", "--T", "11.6", "--maxit", "200"]
DATASET_MEAN_FIELD = "lmf"
SOLVER_THREADS = "10"
SAME_SOLUTION_DEVIATION = 0.01


def main() -> None:
    compare_with_dataset(compute_cascade(CHECKED_EPS))
    for eps in FITTED_EPS:
        save_cascade(compute_cascade(eps), result_file(eps))


def cascade_name(eps: float) -> str:
    return f"th{THETA:.2f}_xi10_eps{eps:g}"


def result_file(eps: float) -> Path:
    return Path(__file__).parent / "cascades" / f"{cascade_name(eps)}.npz"


def compute_cascade(eps: float) -> TheoryCascade:
    folder = CACHE / "solver" / cascade_name(eps)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    parameter_file = folder / "params.json"
    write_params(parameter_file, theta=THETA, eps=eps, w0w1=W0W1)
    environment = os.environ | {
        "IPT_PARAMS": str(parameter_file),
        "IPT_TERMS": DATASET_MEAN_FIELD,
        "IPT_NPROC": SOLVER_THREADS,
    }
    sweep = [sys.executable, "-m", "sweep", *DATASET_SWEEP, "--dir", str(folder)]
    retry_unconverged = [sys.executable, "-m", "fill", str(folder)]
    subprocess.run(sweep, env=environment, check=True)
    subprocess.run(retry_unconverged, env=environment, check=True)
    return TheoryCascade.load(folder)


def compare_with_dataset(computed: TheoryCascade) -> None:
    expected = ch.load_theory(cascade_name(CHECKED_EPS), mirror=False)
    fillings, computed_rows, expected_rows = np.intersect1d(
        computed.nu, expected.nu, return_indices=True
    )
    expected_spectra = expected.Af[expected_rows]
    differences = np.abs(computed.Af[computed_rows] - expected_spectra).sum(axis=1)
    deviations = differences / expected_spectra.sum(axis=1)
    same_solution = deviations < SAME_SOLUTION_DEVIATION
    print(f"{len(fillings)} of the dataset's {len(expected.nu)} fillings converged")
    largest_deviation = deviations[same_solution].max()
    print(f"same solution at {same_solution.sum()}, deviating by at most {largest_deviation:.2%}")
    print(f"other solution at filling {fillings[~same_solution]}")


def save_cascade(cascade: TheoryCascade, file: Path) -> None:
    file.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        file,
        w=cascade.w,
        nu=cascade.nu,
        A_f=cascade.Af.astype(np.float32),
        A_c=cascade.Ac.astype(np.float32),
    )


if __name__ == "__main__":
    main()
