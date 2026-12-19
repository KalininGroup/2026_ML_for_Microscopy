"""Challenge 2 on whatever sample the twin account is set to (an unknown sample):

    py -3.14 -m afmac.c2x --algo B2           # recommended
    py -3.14 -m afmac.c2x --algo C
    py -3.14 -m afmac.c2x --algo A            # the original algorithm, unchanged

Only scan, tune and force settings are changed; the result is saved under
results/c2x/runs/.  The API key is read from SMARTAFM_KEY or ~/.smartafm/key.
"""
import argparse
import time
from pathlib import Path

from afmac import core
from afmac.c2x import runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="B2", choices=["A", "B", "B2", "C"])
    ap.add_argument("--no-verify", action="store_true", help="skip the 8-line full-frame verification")
    a = ap.parse_args()
    from afmac.client import SmartAFM
    res = runner.run(SmartAFM(), algo=a.algo, verify=not a.no_verify)
    out = Path(__file__).resolve().parents[2] / "results" / "c2x" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"c2{a.algo}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    core.save(res, p)
    cv = res["coverage"]
    ch = res.get("choice", {})
    print(f"algorithm {a.algo}: {'stable repulsive setting found' if res.get('achieved', True) else 'NOT achieved'}; "
          f"A0 {ch.get('A0', 0)*1e9:.1f} nm r {ch.get('r', 0):.3f} gain {ch.get('gain', 0):.1f}")
    print(f"final image: {100*cv['rep_frac']:.3f} % repulsive ({cv['nonrep']} readings on {cv['lines_affected']} lines), "
          f"peak force {cv['fmax_nN']:.1f} nN, 99th percentile {cv['f99_nN']:.1f} nN, median {cv['fmed_nN']:.1f} nN")
    print(f"saved {p}")


if __name__ == "__main__":
    main()
