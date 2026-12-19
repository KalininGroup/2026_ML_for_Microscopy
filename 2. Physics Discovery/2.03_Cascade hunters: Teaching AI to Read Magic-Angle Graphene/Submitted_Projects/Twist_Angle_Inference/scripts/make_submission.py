"""Build a submission CSV for a split.

    python scripts/make_submission.py --split test --out submissions/run1.csv
    python scripts/make_submission.py --split dev            # scores it instead of writing

Until C's pipeline lands, --baseline runs the organisers' matcher so the plumbing stays tested.
"""
import argparse, sys
import cascade_hunters as ch
from ch_team import harness
from ch_team.inference import write_submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline", action="store_true", help="use the organisers' baseline matcher")
    a = ap.parse_args()

    if a.baseline:
        from cascade_hunters.baseline import Baseline
        B = Baseline()
        fn = lambda pe: dict(theta=(p := B.predict(pe["didv"], pe["gate"]))["theta"], eps=p["eps"], w0w1=p["w0w1"])
    else:
        from ch_team.inference import predict as fn

    sub = harness.run(fn, a.split)
    if a.out:
        print("wrote", write_submission(sub.values(), a.out), f"({len(sub)} rows)")
    if a.split == "dev":
        print(harness.scoreboard(sub))
    elif not a.out:
        sys.exit("--out is required for the test split")


if __name__ == "__main__":
    main()
