# Author: William W. Hyatt II

"""Locate one contact per complete 306-point AFM retraction in acquisition order."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, cnn_model, rescnn, v2_models
from . import contact_model as tree
from .curves import read_csv
from .report_data import INLINE_LIMIT, ReportWriter
from .routing import POLICIES, classify


MODELS = Path(__file__).resolve().parent / "models"
N = tree.N_POINTS
WEIGHTS = ("xgb.ubj", "cnn.pt", "pretrained.pt")


def _checksums(folder):
    """Calculate a SHA-256 checksum for each model file."""
    return {name: hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in WEIGHTS}


def save_checksums(folder):
    """Save the checksums with the newly trained models."""
    with (folder/"sha256.json").open("x", encoding="utf-8") as manifest:
        json.dump(_checksums(folder), manifest, indent=2, sort_keys=True)
        manifest.write("\n")


def verify_weights(folder):
    """Check that the model files match their saved checksums."""
    manifest = json.loads((folder/"sha256.json").read_text(encoding="utf-8"))
    if manifest != _checksums(folder):
        raise ValueError("Model checksum mismatch. Restore all weights from the same release.")


def predictor(models=MODELS, device="cpu", method="xgb", *, review_policy="standard"):
    """Load the models and set how to pick and review contact points."""
    from .adaptive_rule import decide

    if method not in ("xgb", "adaptive"):
        raise ValueError("Choose xgb or adaptive")
    if review_policy not in POLICIES:
        raise ValueError("Choose standard or strict for review_policy")
    models = Path(models)
    verify_weights(models)
    device = rescnn.resolve_device(device)
    booster = tree.load(models / "xgb.ubj", threads=2)
    compact = cnn_model.load(models / "cnn.pt", threads=2, device=device)
    nets = v2_models.load(models / "pretrained.pt", device)
    if len(nets) != 3:
        raise ValueError("Expected three pretrained networks in pretrained.pt")

    def predict(force):
        """Find the contact point for each curve and flag any that need review."""
        force = np.asarray(force)
        if force.dtype.kind != "f":
            raise ValueError("Supply floating-point force in nN, calibrated before inference.")
        force = np.require(force, dtype=np.float64, requirements=["C", "W"])
        if (force.ndim != 2 or force.shape[1] != N or not len(force)
                or not np.isfinite(force).all() or (np.ptp(force, axis=1) == 0).any()):
            raise ValueError(f"Expected nonflat, finite retractions with {N} samples each")
        xgb = tree.scores(booster, tree.features(force))
        cnn = cnn_model.scores(compact, cnn_model.features(force))
        unets = np.stack([rescnn.predict_cdf(net, force) for net in nets])
        if not all(np.isfinite(a).all() for a in (xgb, cnn, unets)):
            raise ValueError("Nonfinite model output")
        decision = decide(force, xgb, cnn, unets)
        point = np.asarray(decision["point"])
        ensemble_review = np.asarray(decision["review"])
        if (point.shape != (len(force),) or not np.isin(point, np.arange(1, N+1)).all()
                or ensemble_review.shape != point.shape
                or not np.isin(ensemble_review, [False, True]).all()):
            raise ValueError("Invalid contact point or review flag")
        bases = np.stack([tree.decode(cdf)+1 for cdf in (xgb, cnn, unets.mean(0))])
        chosen = point.astype(int) if method == "adaptive" else bases[0]
        gap = np.abs(bases[0] - bases[2])
        review, reason = classify(gap, decision.get("xgb_width"), review_policy)
        result = pd.DataFrame(dict(method=method, predicted_point=chosen, adaptive_point=point.astype(int),
                                   review=review, gap_samples=gap, ensemble_review=ensemble_review.astype(bool),
                                   xgb=bases[0], cnn=bases[1], pretrained=bases[2],
                                   spread=np.ptp(bases, axis=0)))
        for key, value in decision.items():
            if key != "point" and key not in result and np.shape(value) == point.shape:
                result[key] = value
        if review_policy == "strict":
            result["review_policy"] = review_policy
            result["review_reason"] = reason
            result["automatic"] = ~review
        return result
    return predict


def _matrix(path):
    """Open a NumPy file and check for 306 values per curve."""
    if path.suffix.lower() != ".npy":
        raise ValueError("Use a .npy array for each matrix.")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(values, np.ndarray):
        values.close()
        raise ValueError(f"{path.name} must be a single NumPy array")
    if values.ndim == 1:
        values = values[None, :]
    if (values.ndim != 2 or not len(values) or values.shape[1] != N
            or values.dtype.kind not in "fiu"):
        raise ValueError(f"{path.name} must have shape ({N},) or (curves, {N})")
    return values


def batches(source, x_path, batch_size):
    """Read the curves in batches with their IDs and any available displacement data."""
    if source.suffix.lower() == ".csv":
        if x_path is not None:
            raise ValueError("CSV inputs already contain x_nm. Use --x-nm only with .npy force.")
        curves = read_csv(source, labeled=False)
        force, axis = curves.force, curves.x
    elif source.suffix.lower() == ".npy":
        curves = None
        force = _matrix(source)
        if force.dtype.kind != "f":
            raise ValueError("Supply floating-point force in nN. Raw integer counts require calibration.")
        axis = _matrix(x_path) if x_path is not None else None
        if axis is not None and len(axis) not in (1, len(force)):
            raise ValueError("Supply one x axis or one per curve")
    else:
        raise ValueError("Input must be a long-format .csv or a force .npy")
    for start in range(0, len(force), batch_size):
        sl = slice(start, start+batch_size)
        values = force[sl]
        ids = np.arange(start+1, start+1+len(values))
        meta = (curves.meta.iloc[sl].reset_index(drop=True) if curves is not None
                else pd.DataFrame(dict(source=source.name, curve_id=ids)))
        meta.insert(0, "trace_id", ids)
        x = None
        if axis is not None:
            x = np.asarray(axis if len(axis) == 1 else axis[sl], dtype=float)
            if (not np.isfinite(x).all() or (np.diff(x) > 1e-6).any()
                    or (x[:, 0] <= x[:, -1]).any()):
                raise ValueError("Expected finite, decreasing x_nm in retract order")
            x = np.broadcast_to(x, values.shape)
        yield meta, values, x


def state_table(meta, values, x, point):
    """Label samples before, at and after contact as 0, 1 and 2."""
    table = meta.loc[meta.index.repeat(N)].reset_index(drop=True)
    table["point_index"] = np.tile(np.arange(1, N+1), len(values))
    table["x_nm"] = x.ravel() if x is not None else ""
    table["force_nN"] = values.ravel()
    table["state"] = (np.sign(np.arange(1, N+1) - point[:, None])+1).ravel()
    return table


def run(args):
    """Save the contact points and any requested review files or sample labels."""
    if not args.source.is_file():
        raise ValueError(f"Input file does not exist: {args.source}")
    automatic_out, review_out = args.automatic_out, args.review_out
    if args.review_policy == "strict":
        automatic_out = automatic_out or args.out.with_name(args.out.stem + "_automatic.csv")
        review_out = review_out or args.out.with_name(args.out.stem + "_review.csv")
    destinations = [p for p in (args.out, args.states, review_out, automatic_out, args.report)
                    if p is not None]
    if len(set(p.resolve() for p in destinations)) != len(destinations) or any(
            p.exists() for p in destinations):
        raise ValueError("Choose new, distinct output filenames. Existing files are preserved.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    predict = predictor(args.models, args.device, args.method, review_policy=args.review_policy)
    total = flagged = 0
    with ExitStack() as cleanup, ExitStack() as streams:
        report = ReportWriter(args.report, streams, cleanup) if args.report else None
        files = {}
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            files[path] = streams.enter_context(path.open("x", newline="", encoding="utf-8"))
            cleanup.callback(path.unlink, missing_ok=True)
        for meta, values, x in batches(args.source, args.x_nm, args.batch_size):
            scores = predict(values)
            point = scores.predicted_point.to_numpy()
            index = (np.arange(len(values)), point-1)
            meta_out = pd.concat([meta, scores], axis=1)
            meta_out["predicted_x_nm"] = x[index] if x is not None else ""
            meta_out["predicted_force_nN"] = values[index]
            meta_out.to_csv(files[args.out], header=total == 0, index=False)
            if review_out:
                meta_out.loc[meta_out.review].to_csv(files[review_out], header=total == 0, index=False)
            if automatic_out:
                meta_out.loc[~meta_out.review].to_csv(files[automatic_out], header=total == 0, index=False)
            if report:
                report.add_batch(meta_out, values, x)
            if args.states:
                state_table(meta, values, x, point).to_csv(files[args.states], header=total == 0, index=False)
            total += len(values)
            flagged += int(scores.review.sum())
        if report:
            report.finish(files[args.report])
        streams.close()
        cleanup.pop_all()
    print(f"Wrote {total} predictions to {args.out}. Flagged {flagged} for review.")
    if args.states:
        print(f"Wrote {total*N} sample states to {args.states}.")
    if automatic_out:
        print(f"Wrote {total-flagged} predictions eligible for automation to {automatic_out}.")
    if review_out:
        print(f"Wrote {flagged} flagged predictions to {review_out}.")
    if report:
        print(f"Wrote an editable review for all {total} curves to {args.report}.")
        if report.sidecar is not None:
            print(f"Open the HTML and select its companion data file {report.path}.")


def self_test(models, device, review_policy="standard"):
    """Check the model files and run a prediction on two synthetic curves."""
    predict = predictor(models, device, review_policy=review_policy)
    t = np.arange(1, N+1, dtype=float)
    force = np.abs(t - np.array([[90.0], [160.0]])) / 17
    rows = predict(force)
    if len(rows) != 2 or not rows.predicted_point.equals(rows.xgb):
        raise RuntimeError("Unexpected output from the model self-test")
    print(f"AFM Contact {__version__} passed. Verified 3 model files and scored 2 synthetic curves.")


def main(argv=None):
    """Read the command line options and run the self-test or predict contact points."""
    p = argparse.ArgumentParser(prog="afm-contact", description=__doc__)
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    p.add_argument("--self-test", action="store_true", help="Verify model files and score synthetic data")
    p.add_argument("source", type=Path, nargs="?",
                   help="CSV with curve_id, point_index, x_nm, force_nN, or float .npy in nN")
    p.add_argument("--out", type=Path, default=Path("predictions.csv"))
    p.add_argument("--method", choices=["xgb", "adaptive"], default="xgb",
                   help="Choose the reported contact and optional state transition (default xgb)")
    p.add_argument("--states", type=Path, help="Also write a long CSV with state 0, 1 or 2")
    p.add_argument("--review-policy", choices=POLICIES, default="standard",
                   help="Standard flags gaps >10. Strict also flags XGBoost widths >10 "
                        "and automatically writes both split CSVs.")
    p.add_argument("--review-out", type=Path,
                   help="All flagged predictions (strict default: <out stem>_review.csv)")
    p.add_argument("--automatic-out", type=Path,
                   help="All unflagged predictions (strict default: <out stem>_automatic.csv)")
    p.add_argument("--report", type=Path,
                   help="Review all curves, edit contacts and export final CSV in an offline HTML viewer. "
                        f"Above {INLINE_LIMIT:,} curves, also creates <report>.afmdata.")
    p.add_argument("--x-nm", type=Path, help="Optional .npy axis in nm for .npy inputs")
    p.add_argument("--models", type=Path, default=MODELS, help="Folder containing release weights")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cpu", help="Neural inference device, e.g. cpu or cuda:0")
    args = p.parse_args(argv)
    try:
        if args.self_test:
            if args.source is not None:
                p.error("Run --self-test separately from prediction.")
            return self_test(args.models, args.device, args.review_policy)
        if args.source is None:
            p.error("Supply a CSV or NPY file, or use --self-test.")
        run(args)
    except (ValueError, OSError, RuntimeError, FloatingPointError, EOFError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
