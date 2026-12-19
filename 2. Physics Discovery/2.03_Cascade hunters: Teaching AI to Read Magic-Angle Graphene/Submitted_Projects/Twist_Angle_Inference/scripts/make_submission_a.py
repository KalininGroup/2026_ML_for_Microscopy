"""Build a submission CSV with module A's pipeline (ch_team.a_inference). Lab log entry 37.

    python scripts/make_submission_a.py --split test --out submissions/archive/a_test_v1_margin.csv
    python scripts/make_submission_a.py --split dev            # scores it instead of writing

The team's submission is built by scripts/make_submission.py (C's pipeline, ch_team.inference). This
script keeps A's pipeline reproducible without changing that file: it produced
submissions/archive/a_test_v1_margin.csv (formerly submissions/test_v1_margin.csv).
"""
import argparse, sys, time
import cascade_hunters as ch
from ch_team import harness, cache
from ch_team.inference import write_submission
from ch_team.a_inference import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # Fit every item in parallel first (cached), so the sequential predict loop is all cache hits.
    t0 = time.time()
    cache.fit_many([ch.load_pseudo(pid, a.split) for pid in ch.pseudo_ids(a.split)])
    print(f"fitted {a.split} in {time.time() - t0:.0f} s")
    sub = harness.run(predict, a.split)
    if a.out:
        print("wrote", write_submission(sub.values(), a.out), f"({len(sub)} rows)")
    if a.split == "dev":
        print(harness.scoreboard(sub))
    elif not a.out:
        sys.exit("--out is required for the test split")


if __name__ == "__main__":
    main()
