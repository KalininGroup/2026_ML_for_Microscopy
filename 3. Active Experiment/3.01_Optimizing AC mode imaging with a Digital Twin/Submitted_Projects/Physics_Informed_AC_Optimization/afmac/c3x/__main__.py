"""Challenge 3 on whatever sample the twin account is set to (an unknown sample):

    py -3.14 -m afmac.c3x --algo B3           # B with its benchmark fixes (see docs/C3_report.md)
    py -3.14 -m afmac.c3x --algo B            # B as benchmarked
    py -3.14 -m afmac.c3x --algo C | D
    py -3.14 -m afmac.c3x --algo A            # the original algorithm, unchanged

Only scan, tune and feedback settings are changed (never the sample); the result is saved
under results/c3x/runs/.  The API key is read from SMARTAFM_KEY or ~/.smartafm/key.
"""
import argparse
import time
from pathlib import Path

from afmac import core
from afmac.c3x import runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="B", choices=["A", "B", "B3", "C", "D"])
    a = ap.parse_args()
    from afmac.client import SmartAFM
    twin = SmartAFM()
    busy = [r for r in twin.runs() if r.get("status") in ("queued", "running")]
    if busy:
        raise SystemExit(f"the twin account has {len(busy)} run(s) queued or running; not starting")
    res = runner.run(twin, algo=a.algo)
    out = Path(__file__).resolve().parents[2] / "results" / "c3x" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"c3{a.algo}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    core.save(res, p)
    im, t, ch = res["image"], res["time"], res.get("choice", {})
    print(f"algorithm {a.algo}: A0 {ch.get('A0', 0)*1e9:.1f} nm r {ch.get('r', 0):.2f} gain {ch.get('gain', 0):.1f}; "
          f"final rate {res.get('final_rate', 0):.2f} Hz (effective {t['effective_rate']:.2f} Hz)")
    print(f"final image: {100*im['att_frac']:.3f} % attractive ({im['nonatt']} readings on {im['lines_affected']} lines), "
          f"peak force {im['fmax_nN']:.1f} nN, 99th percentile {im['f99_nN']:.2f} nN")
    print(f"instrument time: tuning {t['tuning_sim_s']:.1f} s + frame {t['frame_sim_s']:.1f} s; "
          f"wall time {t['total_wall_s']:.0f} s")
    print(f"saved {p}")


if __name__ == "__main__":
    main()
