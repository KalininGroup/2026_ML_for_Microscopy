"""Write configs/a3/<variant>.json from the fit JSON (training-derived biases and scales only).

Usage: .venv/bin/python approaches/a3/make_configs.py FIT.json FIT_SHA256 TRAIN_SHA
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from variants import ORDER, params_for  # noqa: E402

ROLE = {
    "core": "primary candidate: relative reset geometry, pinned fractions, reset jumps, plateau-referenced branch "
            "energies and central weight",
    "absolute": "calibration-robustness control: raw gate positions, spacings and widths (V) and signed energies (meV)",
    "energy": "family control: branch energies (reset jumps, plateau-referenced trajectory) alone",
    "geometry": "family control: reset and pinning geometry alone",
    "no_pin": "incremental-information control: core without the pinned-plateau geometry (P1, b0, w0)",
    "asym": "incremental-information control: core plus signed fixed-filling spectral asymmetry",
    "alternative": "secondary candidate: core features with a shrunk residual-correlation (Mahalanobis) distance",
}


def main(fit_path, fit_sha, train_sha):
    fit = json.loads(Path(fit_path).read_text())
    out = HERE.parents[1] / "configs" / "a3"
    out.mkdir(parents=True, exist_ok=True)
    for v in ORDER:
        plan = (f"a3/{v} - {ROLE[v]}. Predeclared in notes/a3/prereg.md (hypotheses H1-H3, comparator "
                f"baseline/official on the same tune runner, cap of 8 tuning looks, one deterministic run, no rerolls, "
                f"selection only between core and alternative by tuning weighted near-hit, ties to core). Feature "
                f"biases/scales fitted on training indices [0, 1032) by approaches/a3/fit.py at commit {train_sha} "
                f"(fit JSON sha256 {fit_sha}); references are the 86 public IPT cascades rendered in build().")
        cfg = {"plan": plan, "seed": 31, "params": params_for(v, fit)}
        (out / f"{v}.json").write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
        print("wrote", out / f"{v}.json")


if __name__ == "__main__":
    main(*sys.argv[1:4])
