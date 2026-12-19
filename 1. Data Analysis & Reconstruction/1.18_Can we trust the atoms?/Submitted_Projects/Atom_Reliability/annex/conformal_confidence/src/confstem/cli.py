"""CLI: confstem run / confstem predict."""

import argparse
import csv
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np


def _predict_with(method, sigma):
    from atoms_challenge.baseline import predict as baseline_predict

    if method == "raw":
        return partial(baseline_predict, sigma=0.0)
    return partial(baseline_predict, sigma=sigma)


def cmd_run(args):
    from . import pipeline as pl

    predict = _predict_with(args.method, args.sigma)
    samples = pl.load_dataset(args.prepared)
    if args.limit:
        samples = samples[: args.limit]

    # Los splits OFICIALES del manifest se respetan: el modelo solo se ajusta
    # y calibra en escenas de desarrollo (validation/dev/train); el test
    # oficial queda intacto para la evaluacion final tras el congelado.
    splits_present = {s["row"].get("split", "") for s in samples}
    if "test" in splits_present and "validation" in splits_present:
        dev = [s for s in samples if s["row"]["split"] != "test"]
        heldout = [s for s in samples if s["row"]["split"] == "test"]
        sub = pl.split_by_group(dev, seed=args.seed)
        sub["official_test"] = heldout
    else:
        sub = pl.split_by_group(samples, seed=args.seed)
    splits = sub
    print(
        "muestras por split:",
        {k: len(v) for k, v in splits.items()},
        file=sys.stderr,
    )

    records = {k: pl.build_features(v, predict=predict, seed=args.seed) for k, v in splits.items()}
    for k, recs in records.items():
        for r in recs:
            r["split"] = k

    # --- ajuste en train, decision de umbral de score en val si hace falta
    X_train = pl.matrix(records["train"])
    y_train = np.array([r["failed"] for r in records["train"]], float)
    if len(np.unique(y_train)) < 2:
        print("AVISO: train tiene una sola clase; el modelo no puede ajustarse.", file=sys.stderr)
    model = pl.fit_logistic(X_train, y_train, l2=args.l2)

    for recs in records.values():
        for r in recs:
            # score = P(imagen NO fallida): mayor = mas confiable.
            r["score"] = float(pl.reliability(model, pl.matrix([r]))[0])
            r["baseline_score"] = r["baseline_image_confidence"]

    # --- calibracion conformal: seleccion en val, garantia en calibration
    calibration = pl.calibrate(
        records["val"],
        records["calibration"],
        alphas=tuple(args.alphas),
        delta=args.delta,
        min_accept_frac=args.min_accept_frac,
    )

    # --- evaluacion: modelo vs confianza baseline
    report = {"method": args.method, "sigma": args.sigma, "splits": {}}
    for split in ("train", "val", "calibration", "test", "official_test"):
        recs = records[split]
        report["splits"][split] = {
            "conformal_score": pl.evaluate_confidence(recs, "score"),
            "baseline_confidence": pl.evaluate_confidence(recs, "baseline_score"),
        }
    report["calibration"] = calibration

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    pl.save_config(
        out / "config.json",
        model,
        calibration,
        meta={
            "method": args.method,
            "sigma": args.sigma,
            "seed": args.seed,
            "n_train": len(records["train"]),
            "n_calibration": len(records["calibration"]),
            "n_test": len(records.get("test", [])),
            "n_official_test": len(records.get("official_test", [])),
            "feature_keys": pl.FEATURE_KEYS,
        },
    )
    # Features por imagen para transparencia (submission).
    with (out / "features.csv").open("w", newline="") as fh:
        keys = pl.FEATURE_KEYS
        writer = csv.DictWriter(
            fh, fieldnames=["image_id", "group_id", "split", "f1", "failed", "score", "baseline_score", *keys]
        )
        writer.writeheader()
        for split, recs in records.items():
            for r in recs:
                row = {
                    "image_id": r["image_id"],
                    "group_id": r["group_id"],
                    "split": split,
                    "f1": f"{r['f1']:.4f}",
                    "failed": int(r["failed"]),
                    "score": f"{r['score']:.6f}",
                    "baseline_score": f"{r['baseline_score']:.6f}",
                }
                row.update({k: f"{r['features'][k]:.6g}" for k in keys})
                writer.writerow(row)

    print(json.dumps(report, indent=2))
    return 0


def cmd_predict(args):
    """Genera el CSV de prediccion con image_confidence = score conformal."""
    from . import pipeline as pl

    cfg = pl.load_config(args.config)
    predict = _predict_with(cfg["meta"]["method"], cfg["meta"]["sigma"])
    samples = pl.load_dataset(args.prepared)
    rows = []
    for s in samples:
        out = predict(s["image"])
        feats = pl.image_features(s["image"], predict=predict, seed=cfg["meta"]["seed"])
        score = float(pl.reliability(cfg["model"], pl.matrix([{"features": feats}]))[0])
        xy = np.asarray(out["xy"], float).reshape(-1, 2)
        if len(xy) == 0:
            rows.append(
                {
                    "image_id": s["row"]["image_id"],
                    "x": "",
                    "y": "",
                    "confidence": "",
                    "image_confidence": f"{score:.6f}",
                }
            )
            continue
        for (x, y), c in zip(xy, out["confidence"]):
            rows.append(
                {
                    "image_id": s["row"]["image_id"],
                    "x": f"{x:.4f}",
                    "y": f"{y:.4f}",
                    "confidence": f"{float(c):.6f}",
                    "image_confidence": f"{score:.6f}",
                }
            )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["image_id", "x", "y", "confidence", "image_confidence"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} filas -> {out_path}", file=sys.stderr)
    return 0


def cmd_plot(args):
    from .plots import main_report

    for p in main_report(args.report, args.features, args.out_dir):
        print(p)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="confstem", description="Confianza conformal STEM")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="Entrena, calibra y evalua en un dataset preparado")
    p.add_argument("--prepared", required=True, help="Directorio con manifest.csv + images/")
    p.add_argument("--out", default="outputs/confstem")
    p.add_argument("--method", choices=["raw", "gaussian"], default="raw")
    p.add_argument("--sigma", type=float, default=1.0, help="Sigma del realce gaussian")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--min-accept-frac", type=float, default=0.1)
    p.add_argument("--limit", type=int, default=0, help="Solo las primeras N imagenes (debug)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("predict", help="CSV de submission con image_confidence conformal")
    p.add_argument("--config", required=True, help="config.json congelado")
    p.add_argument("--prepared", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("plot", help="Figuras de riesgo-cobertura y score")
    p.add_argument("--report", default="outputs/confstem/report.json")
    p.add_argument("--features", default="outputs/confstem/features.csv")
    p.add_argument("--out-dir", default="outputs/confstem/figures")
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
