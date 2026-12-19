"""Challenge 4 on whatever sample the twin account is set to (an unknown sample):

    py -3.14 -m afmac.c4x --algo B        # recommended until the benchmark says otherwise
    py -3.14 -m afmac.c4x --algo D | C | fixed
    py -3.14 -m afmac.c4x --algo A        # the original self_tuning_feedback, unchanged

Only scan, tune and feedback settings are changed (never the sample); only instrument channels
are requested for B/C/D/fixed (no Truth).  The result is saved under results/c4x/runs/.
The API key is read from SMARTAFM_KEY or ~/.smartafm/key.
"""
import argparse
import time
from pathlib import Path

from afmac import core
from afmac.c4x import runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="B", choices=["A", "B", "C", "D", "D2", "fixed"])
    a = ap.parse_args()
    from afmac.client import SmartAFM
    twin = SmartAFM()
    busy = [r for r in twin.runs() if r.get("status") in ("queued", "running")]
    if busy:
        raise SystemExit(f"the twin account has {len(busy)} run(s) queued or running; not starting")
    res = runner.run(twin, algo=a.algo)
    out = Path(__file__).resolve().parents[2] / "results" / "c4x" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{a.algo}.json"
    core.save(res, p)
    print(f"saved {p}")


if __name__ == "__main__":
    main()
