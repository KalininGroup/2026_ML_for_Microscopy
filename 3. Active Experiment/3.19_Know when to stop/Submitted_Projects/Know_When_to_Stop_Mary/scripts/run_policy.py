"""Step 3: run our decision policy and the controls on the held-out specimens.

Needs the 30 saved models (run scripts/train_ensembles.py first).
Writes policy_rows.csv, decision_trace.csv, summary.json and
figures/error_cost_coverage.png to the work dir, and prints report examples.

    python scripts/run_policy.py
    python scripts/run_policy.py --dir /content/drive/MyDrive/michack_models_v2
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

from stop_policy import config as C  # noqa: E402
from stop_policy.evaluate import (  # noqa: E402
    plot_error_cost_coverage, print_examples, print_per_specimen, print_results, print_trace)
from stop_policy.policy import run_policies  # noqa: E402
from stop_policy.records_io import write_csv  # noqa: E402
from stop_policy.train import fold_ensembles  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help="folder with the models; outputs go here too")
    ap.add_argument("--data", default=str(C.data_dir()))
    a = ap.parse_args()
    if a.dir:
        os.environ["STOP_POLICY_DIR"] = a.dir
    folder, device = C.work_dir(), C.get_device()

    dataset = Dataset(a.data)
    ens = fold_ensembles(dataset, folder, device, allow_train=False)
    rows, trace = run_policies(dataset, ens, device)
    S = summarize(rows, C.TOL)

    print_results(S)
    print_per_specimen(S)
    print_trace(trace)
    print_examples(trace)

    write_csv(folder / "policy_rows.csv", rows)
    write_csv(folder / "decision_trace.csv", trace)
    (folder / "summary.json").write_text(json.dumps(S, indent=2, default=float) + "\n")
    (folder / "figures").mkdir(exist_ok=True)
    plot_error_cost_coverage(S, out_path=folder / "figures" / "error_cost_coverage.png")
    print("\nsaved policy_rows.csv, decision_trace.csv, summary.json, figures/error_cost_coverage.png to", folder)


if __name__ == "__main__":
    main()
