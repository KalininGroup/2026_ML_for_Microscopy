"""Does the truth-free noise budget transfer to real vacuum holograms?

Public HoloDenoiser vacuum pairs (Zenodo 22226804): 38 object/reference pairs
over a 100x exposure range, two detector modes (counting, linear) and two dose
settings. Both holograms are vacuum, so the reconstructed phase should carry no
specimen signal: at most a smooth instrumental difference between the two
exposures. That gives a real-data test without ground truth:

* the measured phase is split into a 3x3 grid of 128x128 blocks (interior of
  the 512x512 field, away from window edges);
* in each block the starter's right-minus-left measurement is computed;
* the *observed* scatter of these nine values (after removing a plane fitted
  across block centres, which absorbs any linear instrumental gradient) is
  compared with the scatter *predicted* by the noise budget from that single
  pair, with no repeats and no detector calibration.

Where observed equals predicted, the error is detector noise and more dose or
frames helps. Where observed exceeds predicted, a systematic floor
(instrumental, fixed-pattern or drift) remains that more frames do not remove.

A naive alternative that assumes Poisson counts with unit gain (variance =
mean) is shown for contrast: it is roughly right for counting mode and wrong
by orders of magnitude for the linear detector.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from holo_challenge.core import measurement, sideband_wave
from holo_challenge.public import dominant_carrier
from .noise import model_hologram, noise_variance

RADIUS = 12
BLOCK = 128
OFFSET = 64  # 3x3 blocks covering rows/cols 64..448


def _phase(obj, ref, carrier, radius):
    ow, _ = sideband_wave(obj, carrier, radius)
    rw, _ = sideband_wave(ref, carrier, radius)
    ph = np.unwrap(np.unwrap(np.angle(ow * np.conj(rw)), axis=0), axis=1)
    return ph - ph.mean()


def block_values(phase):
    vals, centres = [], []
    for i in range(3):
        for j in range(3):
            r0, c0 = OFFSET + i * BLOCK, OFFSET + j * BLOCK
            vals.append(measurement(phase[r0 : r0 + BLOCK, c0 : c0 + BLOCK]))
            centres.append((i - 1, j - 1))
    return np.array(vals), np.array(centres, float)


def plane_residual_sd(vals, centres):
    """Scatter of block values after removing a plane across block centres."""
    a = np.column_stack([np.ones(len(vals)), centres])
    coef, *_ = np.linalg.lstsq(a, vals, rcond=None)
    r = vals - a @ coef
    return float(np.sqrt(np.sum(r**2) / (len(vals) - 3)))


def analyse_pair(obj, ref, *, n_boot=24, seed=0, gain_override=None):
    carrier, _ = dominant_carrier(ref)
    phase = _phase(obj, ref, carrier, RADIUS)
    vals, centres = block_values(phase)
    observed = plane_residual_sd(vals, centres)
    mo, mr = model_hologram(obj, carrier, RADIUS), model_hologram(ref, carrier, RADIUS)
    vo, vr = noise_variance(obj, carrier, RADIUS), noise_variance(ref, carrier, RADIUS)
    go, gr = vo / obj.mean(), vr / ref.mean()
    if gain_override is not None:
        go = gr = gain_override
    rng = np.random.default_rng(seed)
    base_vals, _ = block_values(_phase(mo, mr, carrier, RADIUS))
    boot = []
    for _ in range(n_boot):
        po = mo + np.sqrt(go * mo) * rng.standard_normal(mo.shape)
        pr = mr + np.sqrt(gr * mr) * rng.standard_normal(mr.shape)
        bv, _ = block_values(_phase(po, pr, carrier, RADIUS))
        boot.append(bv - base_vals)
    boot = np.array(boot)
    # Predicted sd of the plane-residual statistic: apply the same statistic to
    # each bootstrap noise realisation (the plane fit removes 3 dof as above).
    predicted = float(np.sqrt(np.mean([plane_residual_sd(b, centres) ** 2 for b in boot])))
    per_block = float(np.sqrt(np.mean(boot**2)))
    return {
        "carrier_y": carrier[0],
        "carrier_x": carrier[1],
        "noise_gain_obj": float(vo / obj.mean()),
        "noise_gain_ref": float(vr / ref.mean()),
        "observed_sd_rad": observed,
        "predicted_sd_rad": predicted,
        "predicted_block_sd_rad": per_block,
        "mean_intensity": float(obj.mean()),
    }


def run(root="data/public", output="outputs/experimental", n_boot=24):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = []
    for k, p in enumerate(manifest["pairs"]):
        with Image.open(root / p["object"]) as im:
            obj = np.asarray(im, float)
        with Image.open(root / p["reference"]) as im:
            ref = np.asarray(im, float)
        # Linear-mode frames contain small negative values (offset-corrected);
        # shift so the Poisson-like model has non-negative intensity.
        shift = max(0.0, -min(obj.min(), ref.min()))
        res = analyse_pair(obj + shift, ref + shift, n_boot=n_boot, seed=k)
        naive = analyse_pair(obj + shift, ref + shift, n_boot=n_boot // 2, seed=k, gain_override=1.0)
        rows.append(
            {
                "group": p["group"],
                "detector": p["group"].split("-")[0].lower(),
                "exposure_label": p["exposure_label"],
                **res,
                "naive_poisson_predicted_sd_rad": naive["predicted_sd_rad"],
            }
        )
        print(p["group"], p["exposure_label"], {k2: round(v, 4) if isinstance(v, float) else v for k2, v in res.items()})
    df = pd.DataFrame(rows)
    df["ratio_observed_to_predicted"] = df.observed_sd_rad / df.predicted_sd_rad
    df["excess_sd_rad"] = np.sqrt(np.clip(df.observed_sd_rad**2 - df.predicted_sd_rad**2, 0, None))
    df.to_csv(output / "vacuum_noise_budget.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/public")
    ap.add_argument("--output", default="outputs/experimental")
    ap.add_argument("--n-boot", type=int, default=24)
    a = ap.parse_args(argv)
    df = run(a.root, a.output, a.n_boot)
    print(df.groupby("detector")[["ratio_observed_to_predicted"]].describe())


if __name__ == "__main__":
    main()
