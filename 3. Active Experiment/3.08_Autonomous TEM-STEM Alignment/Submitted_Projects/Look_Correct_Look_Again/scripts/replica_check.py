"""Does our Python score agree with the simulator's?

For each seed the hidden misalignment is revealed, random knob settings are applied through
the sealed microscope, and ``tem_align.aberrations.phase_error`` / ``ronch_score`` of
(knob + hidden) are compared with ``score()``. Half of the settings are near the solution,
where the score is not saturated at 0.

    .venv/bin/python scripts/replica_check.py --seeds 1-10 --per-seed 20
"""

from __future__ import annotations

import argparse

import numpy as np

from tem_align import config as config_module
from tem_align import simulator
from tem_align.aberrations import Aberrations, phase_error, ronch_score, sample_prior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="1-10")
    parser.add_argument("--per-seed", type=int, default=20)
    parser.add_argument("--rng-seed", type=int, default=0)
    args = parser.parse_args()
    cfg = config_module.load()
    rng = np.random.default_rng(args.rng_seed)
    m = simulator.connect(cfg)
    d_error, d_score, n = [], [], 0
    for seed in config_module.parse_seeds(args.seeds):
        m.set(kV=cfg.kv)
        m.challenge("corrector-ronch", seed=seed)
        hidden = Aberrations.from_hidden(m.reveal()["hidden"]["mis"])
        tem = simulator.sealed(cfg, m, "corrector-ronch")
        for i in range(args.per_seed):
            # far from the solution (a fresh prior draw) or within 2 % of it
            knob = sample_prior(rng) if i % 2 else (-hidden) + sample_prior(rng).scaled(0.02 * rng.random())
            defocus, kwargs = knob.knobs()
            tem.set(defocus_nm=defocus)
            tem.aberrations(**kwargs)
            truth = m.score()
            error = phase_error(knob + hidden, cfg.wavelength_pm, cfg.score_cone_mrad)
            d_error.append(abs(error - truth["phase_error"]) / max(truth["phase_error"], 1.0))
            d_score.append(abs(ronch_score(error) - truth["score"]))
            n += 1
        m.end_challenge()
    m.close()
    print(f"{n} settings over seeds {args.seeds} (rng seed {args.rng_seed})")
    print(f"phase error: max relative difference {max(d_error):.4f}, mean {np.mean(d_error):.5f}")
    print(f"score: max absolute difference {max(d_score)}, settings that differ {sum(x > 0 for x in d_score)}")


if __name__ == "__main__":
    main()
