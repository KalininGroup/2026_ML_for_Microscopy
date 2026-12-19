"""The CTF fit's defocus error as a function of the true defocus.

Uses the answer key: on training seeds the astigmatism is cancelled exactly and the true
defocus is stepped through a range; ``analyze("fit_ctf")`` is compared with the truth. The
simulator is deterministic, so the table is a property of its fitter on this specimen area.

    .venv/bin/python scripts/ctf_bias_scan.py --seeds 300000,300001,300002 --out outputs/ctf_bias.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tem_align import config as config_module
from tem_align import simulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="300000,300001,300002")
    parser.add_argument("--start", type=float, default=-170.0)
    parser.add_argument("--stop", type=float, default=-30.0)
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("outputs/ctf_bias.json"))
    args = parser.parse_args()
    cfg = config_module.load()
    m = simulator.connect(cfg)
    wanted = np.arange(args.start, args.stop + 1e-9, args.step)
    table: dict[str, list] = {}
    for seed in config_module.parse_seeds(args.seeds):
        m.set(kV=cfg.kv)
        m.challenge("tem-focus-stig", seed=seed)
        mis = m.reveal()["hidden"]["mis"]
        x, y = -mis["A1"][0], -mis["A1"][1]
        m.aberrations(A1=(float(np.hypot(x, y)), float(np.degrees(np.arctan2(y, x)) / 2 % 180)))
        rows = []
        for value in wanted:
            m.set(defocus_nm=float(value - mis["df"]))
            true = float(m.state()["defocus_nm"]) + mis["df"]  # after knob rounding and clamping
            r = m.analyze("fit_ctf")["result"]
            rows.append([round(true, 2), r["defocus_nm"], r["astigmatism_nm"], r["score"], r["astigmatism_deg"]])
        m.end_challenge()
        table[str(seed)] = rows
        a = np.array(rows)
        ok = np.abs(a[:, 0] - wanted) < 0.06
        print(f"seed {seed}: {ok.sum()} of {len(wanted)} settings reached; fit - true: mean "
              f"{np.mean(a[ok, 1] - a[ok, 0]):+.2f}, sd {np.std(a[ok, 1] - a[ok, 0]):.2f}, "
              f"min {np.min(a[ok, 1] - a[ok, 0]):+.2f}, max {np.max(a[ok, 1] - a[ok, 0]):+.2f}; min fit score {a[ok, 3].min():.2f}")
    m.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"wanted_nm": wanted.tolist(), "columns": ["true_nm", "fit_nm", "astig_nm", "score", "astig_deg"], "seeds": table}))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
