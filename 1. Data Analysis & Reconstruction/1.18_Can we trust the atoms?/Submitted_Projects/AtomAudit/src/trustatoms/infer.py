"""Single-image inference with the frozen AtomAudit release models.

    python -m trustatoms.infer IMAGE [--method gate|raw|gauss1|gauss2|tv|...] [--out DIR]

IMAGE: .npy (2D array), .npz (key 'image'), or an image file readable by
scikit-image (.tif/.png). Writes to DIR:
  predictions.csv   challenge format (image_id,x,y,confidence,image_confidence)
  review_flags.csv  possible missed columns (raw-image candidates) with p_missed
  report.json       method, noise, estimated spacing, estimated F1, warnings
  overlay.png       original | enhanced with detections (colour = trust) and flags

Scope: models were fitted on procedural ParticleLocSeg validation scenes only.
They are validated for lattice spacings of ~7.7-16 px (estimated from the image)
and for the starter's fixed read-out; outside that range the output carries a
warning and the review flags are known not to transfer. Confidence values are
ranking scores, not calibrated probabilities of physical correctness.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit as AU
from . import core

RELEASE = Path(__file__).resolve().parents[2] / "release"
MODEL_FILE = "atomaudit_models_v1.pkl"
# Pinned here, not read from a file next to the model, so a swapped model is refused.
MODEL_SHA256 = "dda67f393c08711be305abf5bc62f7d7f3af164fdc9f04b41c1816899cda17a3"


def load_models(path=None, sha256=MODEL_SHA256):
    path = Path(path or RELEASE / MODEL_FILE)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(
            f"Refusing to unpickle {path}: SHA-256 {digest} does not match the pinned release {sha256}. "
            "Only load model files you produced yourself or the published release."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)  # noqa: S301 - checksum-pinned trusted artifact


def read_image(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False).astype(float)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as d:
            return d["image"].astype(float)
    from skimage import io

    im = io.imread(path).astype(float)
    return im.mean(axis=-1) if im.ndim == 3 else im


def _json_safe(x):
    """NaN/inf -> None so report.json is strict JSON."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def _invalid(image_id, reason, shape=None):
    s = np.zeros(shape if shape else (2, 2))
    report = dict(image_id=image_id, status="invalid_input", reason=reason, method=None, n_columns=0, n_review_flags=0,
                  estimated_f1=None, warnings=[reason], model_sha256=MODEL_SHA256,
                  scope="No measurement was made. The input cannot be analysed by this tool.")
    pred = pd.DataFrame([dict(image_id=image_id, x="", y="", confidence="", image_confidence=0.0)])
    return dict(scaled=s, enhanced=s, xy=np.empty((0, 2)), p_true=np.zeros(0), candidates=pd.DataFrame(columns=["x", "y", "p_missed", "flag"]), predictions=pred, report=report)


def run(image, models, method="gate", image_id="image", k=12):
    image = np.asarray(image, float)
    if image.ndim != 2:
        return _invalid(image_id, f"expected a 2D image, got shape {image.shape}")
    if not np.isfinite(image).all():
        return _invalid(image_id, "image contains NaN or infinite pixels", image.shape)
    if min(image.shape) < 16:
        return _invalid(image_id, f"image too small ({image.shape}); need at least 16x16 px", image.shape)
    lo, hi = np.percentile(image, [1, 99])
    if not hi > lo:
        return _invalid(image_id, "image is blank or nearly constant (1st and 99th intensity percentiles are equal)", image.shape)
    s = core.scale(image)
    noise = core.noise_sigma(s)
    sig_w = core.white_noise_sigma(s)
    if method == "gate":
        method = "gauss1" if sig_w > models["noise_gate_sigma"] else "raw"
    if method not in models["trust"]:
        raise ValueError(f"No frozen trust model for {method}; choose from {sorted(models['trust'])}")
    raw_xy, _ = core.detect(s)
    enh = core.enhance(method, s, sig_w)
    xy, prom = core.detect(enh)
    feats, _ = core.column_features(s, method, xy, prom, noise, sig_w, raw_xy, boot=True, k=k)
    fnames, tmodel = models["trust"][method]
    X = np.column_stack([feats[f] for f in fnames]) if len(xy) else np.empty((0, len(fnames)))
    p_true = tmodel.predict_proba(X)[:, 1] if len(xy) else np.zeros(0)
    # missed-column audit (same candidate generator as evaluation)
    cxy, cprom = AU.candidates(s)
    cz = core.raw_evidence(s, cxy, noise)
    d_pred = core.match_to(cxy, xy)
    keep = d_pred > 2.0
    med_nn = np.median(core.cKDTree(xy).query(xy, 2)[0][:, 1]) if len(xy) > 2 else 10.0
    cand = pd.DataFrame(
        dict(
            x=cxy[keep, 0],
            y=cxy[keep, 1],
            cand_raw_z=cz[keep],
            cand_prom_snr=cprom[keep] / max(noise, 1e-12),
            cand_gap_rel=np.minimum(d_pred[keep], 3 * med_nn) / med_nn,
            cand_border=[min(x, y, s.shape[1] - 1 - x, s.shape[0] - 1 - y, 10.0) for x, y in cxy[keep]],
        )
    )
    amodel, thr = models["audit"][method]
    cand["p_missed"] = amodel.predict_proba(cand[["cand_raw_z", "cand_prom_snr", "cand_gap_rel", "cand_border"]].to_numpy())[:, 1] if len(cand) else []
    cand["flag"] = cand.p_missed >= thr
    e_tp, e_fn = float(p_true.sum()), float(cand.p_missed.sum()) if len(cand) else 0.0
    denom = len(xy) + e_tp + e_fn
    est_f1 = 2 * e_tp / denom if denom else 0.0
    spacing, prominence = core.estimate_spacing(s)
    lo, hi = models["validated_spacing_px"]
    warnings = []
    if not np.isfinite(spacing) or not lo <= spacing <= hi:
        warnings.append(
            f"Estimated lattice spacing {spacing:.1f} px is outside the validated {lo:.1f}-{hi:.1f} px range: "
            "the fixed read-out and the review flags are not validated here (on Wei images wider than 14 px the audit AUROC fell to 0.55-0.74). Consider resampling the image."
        )
    if prominence < models["min_spacing_prominence"]:
        warnings.append("Weak or absent lattice periodicity: the spacing estimate (and the scale check) is unreliable.")
    pred = pd.DataFrame(dict(image_id=image_id, x=xy[:, 0], y=xy[:, 1], confidence=p_true, image_confidence=est_f1))
    if pred.empty:
        pred = pd.DataFrame([dict(image_id=image_id, x="", y="", confidence="", image_confidence=est_f1)])
    report = dict(
        image_id=image_id,
        status="review" if warnings else "ok",
        method=method,
        white_noise_sigma=sig_w,
        noise_gate_sigma=models["noise_gate_sigma"],
        n_columns=int(len(xy)),
        n_low_trust_columns=int((p_true < 0.5).sum()),
        n_review_flags=int(cand.flag.sum()) if len(cand) else 0,
        estimated_f1=est_f1,
        estimated_spacing_px=spacing,
        spacing_prominence=prominence,
        warnings=warnings,
        scope="Ranking scores fitted on procedural synthetic validation scenes; not calibrated probabilities and not physical ground truth.",
        model_sha256=MODEL_SHA256,
    )
    return dict(scaled=s, enhanced=enh, xy=xy, p_true=p_true, candidates=cand, predictions=pred, report=report)


def save(res, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res["predictions"].to_csv(out / "predictions.csv", index=False)
    c = res["candidates"]
    (c[c.flag] if len(c) else c).to_csv(out / "review_flags.csv", index=False)
    (out / "report.json").write_text(json.dumps(_json_safe(res["report"]), indent=1, allow_nan=False))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    ax[0].imshow(res["scaled"], cmap="gray")
    ax[0].set_title("original (percentile-scaled)")
    ax[1].imshow(res["enhanced"], cmap="gray")
    if len(res["xy"]):
        sc = ax[1].scatter(*res["xy"].T, c=res["p_true"], cmap="RdYlBu", vmin=0, vmax=1, s=14, edgecolors="k", lw=0.3)
        fig.colorbar(sc, ax=ax[1], shrink=0.6, label="reference-trained trust ranking score")
    f = c[c.flag] if len(c) else c
    if len(f):
        ax[1].scatter(f.x, f.y, marker="x", s=50, color="magenta", lw=1.5, label="review candidate: possible missed column")
        ax[1].legend(loc="lower left", fontsize=8)
    r = res["report"]
    est = f"{r['estimated_f1']:.2f}" if r.get("estimated_f1") is not None else "n/a"
    ax[1].set_title(f"{r['method']}: {r['n_columns']} columns, {r['n_review_flags']} review flags, est. F1 (ranking score) {est}")
    if r["warnings"]:
        fig.suptitle("WARNING: " + r["warnings"][0][:120] + "...", color="red", fontsize=9)
    for a in ax:
        a.set_axis_off()
    fig.savefig(out / "overlay.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--method", default="gate")
    p.add_argument("--out", default="outputs/infer")
    p.add_argument("--image-id", default=None)
    a = p.parse_args(argv)
    res = run(read_image(a.image), load_models(), a.method, a.image_id or Path(a.image).stem)
    save(res, a.out)
    print(json.dumps(_json_safe(res["report"]), indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
