"""Final evaluation: retrain the best config of each variant with the final seeds, then score each model ONCE on test.

python report/final_eval.py --variants b0 b1 b2 b3

Best config per variant:  B0 variants/b0_baseline (frozen)   B1 variants/b1_human
                          B2 variants/b2_agent/workspace       B3 variants/b3_agent/workspace
Seeds: experiment_spec.yaml seeds.final (0, 1, 2). Same frozen trainer and budget as during the tries.
Writes NEW log files only: logs/<v>/final_runs.jsonl (one line per seed) and logs/<v>/test_results.jsonl
(one line per test evaluation, via the frozen steelseg.evaluate). runs.jsonl is not touched.
Safe to re-run (e.g. after a Colab disconnect): finished seeds are not retrained, and a run that was
already evaluated on test is never evaluated again (checked by scripts/seal_test_set.py)."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from steelseg import logs  # noqa: E402
from steelseg import evaluate as ev  # noqa: E402
from steelseg import train as tr  # noqa: E402
from steelseg.spec import load_spec  # noqa: E402

DIRS = {"b0": "variants/b0_baseline", "b1": "variants/b1_human",
        "b2": "variants/b2_agent/workspace", "b3": "variants/b3_agent/workspace"}

_append = logs.append


def _final_append(variant, filename, record):
    """steelseg.train writes to runs.jsonl; final runs go to final_runs.jsonl instead (src/ stays frozen)."""
    _append(variant, "final_runs.jsonl" if filename == "runs.jsonl" else filename, record)


def run_variant(v, seeds):
    vdir = ROOT / DIRS[v]
    if not (vdir / "model.py").exists() or not (vdir / "config.yaml").exists():
        print(f"{v}: skipped, no config.yaml/model.py in {DIRS[v]}")
        return
    for seed in seeds:
        done = [r for r in logs.read(v, "final_runs.jsonl") if r.get("seed") == seed and r.get("status") == "ok"]
        if done:
            rec = done[-1]
            print(f"{v} seed {seed}: already trained ({rec['run_id']})")
        else:
            print(f"{v} seed {seed}: training ...")
            time.sleep(1.1)  # run ids are <variant>-<time in seconds>: never two runs in the same second
            logs.append = _final_append
            try:
                rec = tr.train(v, DIRS[v], seed, tag=f"final-seed{seed}")
            except Exception as e:  # e.g. outputs folder clash; the trainer itself logs crashes of the model code
                print(f"{v} seed {seed}: could not start training: {e!r}")
                continue
            finally:
                logs.append = _append
            if rec.get("status") != "ok":
                print(f"{v} seed {seed}: training failed, see logs/{v}/final_runs.jsonl")
                continue
        tested = {r["run_id"] for r in logs.read(v, "test_results.jsonl")}
        if rec["run_id"] in tested:
            print(f"{v} seed {seed}: already evaluated on test")
        else:
            ev.evaluate(rec["run_id"], "test")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--variants", nargs="+", default=list(DIRS), choices=list(DIRS))
    args = a.parse_args()
    seeds = load_spec()["seeds"]["final"]
    for v in args.variants:
        run_variant(v, seeds)


if __name__ == "__main__":
    main()
