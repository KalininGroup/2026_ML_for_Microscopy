"""Exporta los assets de la demo web del proyecto titan_column_L1.

Genera, en la carpeta web:

    assets/titan/frames/s000.png … s036.png   recortes reales de las 37 imágenes
    assets/titan/trace.js                     window.TITAN_TRACE = {...}

El reproductor (``demo-titan.html`` + ``assets/titan.js``) usa esa traza para
animar el pipeline: diseño → adquisición → medición → calibración → ajuste →
puntuación, con las imágenes y los números reales del proyecto.

No consulta la verdad oculta: el scorer **oficial** se invoca en un
subproceso y sólo se lee su salida (semillas de práctica).

    source activate.sh
    python scripts/export_demo_assets.py --web-dir /ruta/a/web
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FRAME_SIZE = 48


def load_run(run_dir: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    return manifest, manifest["images"]


def export_frames(run_dir: Path, records: list[dict], outdir: Path) -> list[str]:
    """Un PNG por adquisición: recorte alrededor del haz, con contraste."""
    from PIL import Image

    outdir.mkdir(parents=True, exist_ok=True)
    names = []
    for index, record in enumerate(records):
        image = np.load(run_dir / record["path"]).astype(np.float64)
        positive = image[image > 0]
        if positive.size:
            threshold = float(np.percentile(positive, 99.0))
            ys, xs = np.nonzero(image >= max(threshold * 0.25, 1.0))
            cy = int(ys.mean()) if ys.size else image.shape[0] // 2
            cx = int(xs.mean()) if xs.size else image.shape[1] // 2
        else:
            cy, cx = image.shape[0] // 2, image.shape[1] // 2
        half = FRAME_SIZE // 2
        y0 = max(0, min(image.shape[0] - FRAME_SIZE, cy - half))
        x0 = max(0, min(image.shape[1] - FRAME_SIZE, cx - half))
        crop = image[y0:y0 + FRAME_SIZE, x0:x0 + FRAME_SIZE]
        low, high = np.percentile(crop[crop > 0], [5, 99.7]) if (crop > 0).any() else (0, 1)
        if high <= low:
            high = low + 1.0
        stretched = np.clip((crop - low) / (high - low), 0, 1)
        pixels = (stretched * 255).astype(np.uint8)
        name = f"s{index:03d}.png"
        Image.fromarray(pixels, mode="L").save(outdir / name, optimize=True)
        names.append(name)
    return names


def model_magnification(shots: list[dict], level: str = "L1") -> list[float | None]:
    """Magnificación predicha por el modelo público del organizador."""
    from mlm3.column_oracle.identifiability import NominalModel

    model = NominalModel(level)
    model.set_params({})
    out: list[float | None] = []
    for shot in shots:
        try:
            model.reset()
            for name, value in (shot.get("commands", {}).get("lens") or {}).items():
                model.set_lens(name, value)
            for name, (x, y) in (shot.get("commands", {}).get("deflector") or {}).items():
                model.set_deflector(name, x, y)
            y, _ = model.observables()
            out.append(float(np.exp(y[9])))
        except Exception:
            out.append(None)
    return out


def scorer_rows(submission: Path) -> list[dict]:
    """Filas del scorer oficial (parámetro, verdad, error, accuracy, intervalo)."""
    result = subprocess.run([sys.executable, "-m", "mlm3.column_oracle.score", str(submission)],
                            cwd=ROOT, capture_output=True, text=True, timeout=600)
    rows = []
    pattern = re.compile(
        r"^(\S+)\s+(-?[\d.eE+-]+|missing)\s+([\d.eE+-]+)\s+([\d.]+)\s+([\d.]+)")
    for line in result.stdout.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        parameter, error, prior, accuracy, interval = match.groups()
        rows.append({"parameter": parameter,
                     "error": None if error == "missing" else float(error),
                     "prior_sigma": float(prior),
                     "accuracy": float(accuracy),
                     "interval": float(interval)})
    return rows


def scorer_summary(submission: Path) -> dict | None:
    result = subprocess.run([sys.executable, "-m", "mlm3.column_oracle.score", str(submission)],
                            cwd=ROOT, capture_output=True, text=True, timeout=600)
    match = re.search(r"score\s+([\d.]+)\s+\(accuracy\s+([\d.]+),\s*interval\s+([\d.]+)\)",
                      result.stdout)
    if not match:
        return None
    return {"total": float(match.group(1)), "accuracy": float(match.group(2)),
            "interval": float(match.group(3))}


def build_submission(fit_document: Path, out_path: Path) -> Path:
    """Escribe una submission con el esquema oficial a partir de un fit."""
    import fit

    document = json.loads(fit_document.read_text())
    fit.submission(document, out_path, team="automatic_alignment", floor=0.4)
    return out_path


def parameter_table(archived: dict, current: dict | None,
                    rows_arch: list[dict], rows_cur: list[dict]) -> list[dict]:
    by_arch = {r["parameter"]: r for r in rows_arch}
    by_cur = {r["parameter"]: r for r in rows_cur}
    names = archived["parameters"]
    out = []
    for i, name in enumerate(names):
        element, key = name.rsplit(".", 1)
        arch = by_arch.get(name, {})
        cur = by_cur.get(name, {})
        out.append({
            "name": name, "element": element, "key": key,
            "nominal": float(archived["nominal"][i]),
            "prior_sigma": float(archived["prior_sigma"][i]),
            "est_archived": float(archived["theta"][i]),
            "est_current": float(current["theta"][i]) if current else None,
            "sigma_archived": float((archived.get("posterior_sigma") or [0] * len(names))[i]),
            "lower": float(archived["lower"][i]), "upper": float(archived["upper"][i]),
            "accuracy_archived": arch.get("accuracy"),
            "accuracy_current": cur.get("accuracy"),
            "error_archived": arch.get("error"),
            "error_current": cur.get("error"),
        })
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-dir", type=Path,
                        default=Path("/home/fz/proyectos/microscopia/web"))
    parser.add_argument("--run", type=Path, default=ROOT / "outputs" / "run_L1_seed3")
    parser.add_argument("--observables", type=Path,
                        default=ROOT / "artifacts" / "observables_L1_seed3.json")
    parser.add_argument("--fit-archived", type=Path,
                        default=ROOT / "artifacts" / "fit_L1_seed3_best.json")
    parser.add_argument("--fit-current", type=Path,
                        default=ROOT / "artifacts" / "clean_baseline_L1_seed3_model.json")
    parser.add_argument("--skip-frames", action="store_true")
    args = parser.parse_args(argv)

    outdir = args.web_dir / "assets" / "titan"
    frames_dir = outdir / "frames"
    outdir.mkdir(parents=True, exist_ok=True)

    manifest, records = load_run(args.run)
    observables = json.loads(args.observables.read_text())
    shots = observables["shots"]
    by_shot = {s["shot_id"]: s for s in shots}

    print(f"· exportando {len(records)} fotogramas…")
    frames = ([""] * len(records) if args.skip_frames
              else export_frames(args.run, records, frames_dir))

    print("· predicción del modelo público…")
    predicted = model_magnification(shots)

    archived = json.loads(args.fit_archived.read_text())
    current = json.loads(args.fit_current.read_text()) if args.fit_current.exists() else None

    tmp = outdir / "_tmp"
    tmp.mkdir(exist_ok=True)
    sub_arch = tmp / "submission_archived.json"
    import shutil
    shutil.copy(ROOT / "artifacts" / "submission_L1_seed3.json", sub_arch)
    print("· scorer oficial sobre la entrega archivada…")
    rows_arch = scorer_rows(sub_arch)
    summary_arch = scorer_summary(sub_arch)

    rows_cur, summary_cur = [], None
    if current is not None:
        sub_cur = build_submission(args.fit_current, tmp / "submission_current.json")
        print("· scorer oficial sobre la línea base actual…")
        rows_cur = scorer_rows(sub_cur)
        summary_cur = scorer_summary(sub_cur)

    fisher_path = ROOT / "artifacts" / "fisher_L1.json"
    crb_max = None
    if fisher_path.exists():
        fisher = json.loads(fisher_path.read_text())
        analysis = fisher.get("analyses", {}).get("rich") or fisher
        rows = analysis.get("rows") or []
        if rows:
            crb_max = max(float(r["ratio"]) for r in rows)

    trace = {
        "meta": {
            "level": manifest.get("level", "L1"),
            "seed": manifest.get("seed"),
            "backend": manifest.get("backend"),
            "acquisitions": len(records),
            "budget": 3000,
            "plan_digest": manifest.get("plan_digest"),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "crb_max_ratio": crb_max,
            "score_archived": summary_arch,
            "score_current": summary_cur,
            "score_nominal": {"total": 0.4076, "accuracy": 0.3662, "interval": 0.4697},
            "fit_archived": archived.get("solver", "direct"),
        },
        "params": parameter_table(archived, current, rows_arch, rows_cur),
        "shots": [{
            "shot_id": r["shot_id"], "setting_id": r["setting_id"], "label": r["label"],
            "kind": r["kind"], "frame": frames[i] if i < len(frames) else "",
            "commands": r["commands"], "specimen": r.get("specimen", True),
            "exposure_s": r.get("exposure_s"), "binning": r.get("binning"),
            "pixel_size_m": r.get("pixel_size_m"), "counts": r.get("image_sum"),
            "magnification": by_shot.get(r["shot_id"], {}).get("magnification"),
            "log_magnification": by_shot.get(r["shot_id"], {}).get("log_magnification"),
            "angle_deg": by_shot.get(r["shot_id"], {}).get("angle_deg"),
            "period_m": by_shot.get(r["shot_id"], {}).get("period_m"),
            "beam_radius_m": by_shot.get(r["shot_id"], {}).get("beam_radius_m"),
            "beam_x": (by_shot.get(r["shot_id"], {}).get("beam_cam_m") or [None, None])[0],
            "beam_y": (by_shot.get(r["shot_id"], {}).get("beam_cam_m") or [None, None])[1],
            "flags": by_shot.get(r["shot_id"], {}).get("flags") or [],
            "model_magnification": predicted[i] if i < len(predicted) else None,
            "n_variants": (by_shot.get(r["shot_id"], {}).get("quality") or {}).get("n_variants"),
        } for i, r in enumerate(records)],
        "fit": {
            "archived": {"theta": archived["theta"], "nominal": archived["nominal"],
                         "history": archived.get("history", [])},
            "current": ({"theta": current["theta"], "nominal": current["nominal"],
                         "history": current.get("history", [])} if current else None),
        },
    }

    (outdir / "trace.js").write_text(
        "window.TITAN_TRACE = " + json.dumps(trace, ensure_ascii=False,
                                             separators=(",", ":")) + ";\n",
        encoding="utf-8")
    for path in tmp.glob("*.json"):
        path.unlink()
    tmp.rmdir()

    size = (outdir / "trace.js").stat().st_size / 1024
    frames_size = sum(p.stat().st_size for p in frames_dir.glob("*.png")) / 1024 / 1024
    print(f"· assets/titan/trace.js ({size:.0f} KB) + {len(frames)} fotogramas "
          f"({frames_size:.1f} MB)")
    print(f"· score archivado={summary_arch}  score actual={summary_cur}")


if __name__ == "__main__":
    main()
