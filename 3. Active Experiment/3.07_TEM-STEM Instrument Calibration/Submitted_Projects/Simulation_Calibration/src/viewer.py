"""Pack quantitative comparisons in a self-contained offline viewer."""

import base64
import csv
import json
from pathlib import Path
import numpy as np


def encode(image, low, high):
    if not high > low:
        raise ValueError("Empty contrast range")
    pixels = np.clip((image - low) * 255 / (high - low), 0, 255).round().astype("uint8")
    return base64.b64encode(pixels.tobytes()).decode("ascii")


def comparison(name, obs, pred):
    if obs.shape != pred.shape or obs.shape not in ((224, 224), (256, 256)):
        raise ValueError("Unexpected dimensions")
    if not all(
        np.isfinite(a).all() and a.min() >= 0 and a.mean() > 0 for a in (obs, pred)
    ):
        raise ValueError("Invalid intensities")
    obs = obs.astype(float)
    expected = pred.astype(float) * (obs.mean() / pred.mean(dtype=float))
    if expected.min() <= 0:
        raise ValueError("Nonpositive predicted count")
    residual = (obs - expected) / np.sqrt(expected)
    log = name.startswith("Diffraction")
    a, b = (np.log1p(obs), np.log1p(expected)) if log else (obs, expected)
    limits = np.percentile(a, [0.2, 99.8])
    return dict(
        name=name,
        size=len(obs),
        log=log,
        observed=encode(a, *limits),
        fitted=encode(b, *limits),
        residual=encode(residual, -4, 4),
        rms=float(np.sqrt(np.mean(residual**2))),
    )


def build(out, profile, fit, pairs):
    if len(pairs) != 7:
        raise ValueError("Expected seven image pairs")
    data = dict(
        profile=profile, diagnostics=fit, frames=[comparison(*p) for p in pairs]
    )
    render(out, data)


def inspection(result):
    stats = json.loads((result / "calibration.json").read_text())
    with np.load(result / "inspection.npz", allow_pickle=False) as archive:
        images, sectors, labels = (archive[k] for k in ("pixels", "sectors", "labels"))
    if images.shape != (2, 256, 256) or images.dtype != np.uint8:
        raise ValueError("Invalid gold image pair")
    if sectors.shape != (2, 5, 36) or not np.isfinite(sectors).all() or (sectors.mean(2) <= 0).any():
        raise ValueError("Invalid sector intensities")
    if labels.tolist() != ["111", "200", "220", "311", "222"]:
        raise ValueError("Unexpected ring order")
    with (result / "angular.csv").open(newline="") as stream:
        cv = {(r["source"], r["ring"]): float(r["cv"]) for r in csv.DictReader(stream)
              if r["sectors"] == "36" and r["halfwidth"] == "2"}
    rings = []
    for i, (label, measured, predicted, error) in enumerate(zip(
        labels.tolist(), stats["observed_px"], stats["target_px"], stats["deviations_px"], strict=True
    )):
        if not (0 < measured < 128 and 0 < predicted < 128 and np.isclose(measured - predicted, error)):
            raise ValueError("Inconsistent ring radii")
        raw = sectors[:, i]
        normalized = raw / raw.mean(1, keepdims=True)
        values = [cv[source, label] for source in ("data", "twin")]
        if not np.allclose(normalized.std(1), values, atol=1e-10, rtol=0):
            raise ValueError("Sector intensities disagree with the published analysis")
        rings.append(dict(label=label, measured=measured, predicted=predicted,
                          error=error, sectors=normalized.tolist(), variation=values))
    return dict(images=[base64.b64encode(x.tobytes()).decode("ascii") for x in images],
                rings=rings, scale=stats["reciprocal_Ainv_per_pixel"], camera=stats["camera_mm"])


def render(out, data):
    web = Path(__file__).parent / "web"
    result = web.parents[1] / "track-b" / "result"
    values = json.loads((result / "grains.json").read_text())
    medians = []
    for n in ("1", "4", "16", "32"):
        batch = np.asarray(values[n])
        if batch.shape != (8,) or not np.isfinite(batch).all() or batch.min() < 0:
            raise ValueError("Invalid orientation batches")
        medians.append(float(np.median(batch)))
    data["gold"] = dict(
        profile=json.loads((result / "gold.profile.json").read_text()),
        **inspection(result),
        medians=medians,
        **{
            name: base64.b64encode((result / (name + ".png")).read_bytes()).decode(
                "ascii"
            )
            for name in ("patterns", "radial", "uniformity")
        },
    )
    html = (web / "index.html").read_text(encoding="utf-8")
    for key, value in [
        ("STYLE", (web / "style.css").read_text(encoding="utf-8")),
        ("SCRIPT", (web / "app.js").read_text(encoding="utf-8")),
        ("DATA", json.dumps(data, allow_nan=False).replace("<", r"\u003c")),
    ]:
        if html.count("{{" + key + "}}") != 1:
            raise ValueError("Invalid template")
        html = html.replace("{{" + key + "}}", value)
    (out / "index.html").write_text(html, encoding="utf-8")
