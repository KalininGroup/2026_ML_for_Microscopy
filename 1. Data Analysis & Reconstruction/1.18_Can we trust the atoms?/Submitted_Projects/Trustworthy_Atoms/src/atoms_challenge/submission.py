"""Reproduce the fixed CPU comparison and generate a portable evidence report."""

from html import escape
import json
from pathlib import Path
import platform

from .audit import run as run_stress_audit
from .baseline import predict
from .data import read_manifest, read_sample
from .metrics import localization_metrics
from .run import compare_columns, evaluate, run_baselines, write_csv
from .stability import plot_failure, refine_detections


def run(dataset, output):
    output = Path(output)
    rows = read_manifest(dataset, "test")
    metadata_path = Path(dataset) / "metadata.json"
    provenance = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    dataset_name = escape(str(provenance.get("dataset", Path(dataset).name)))
    purpose = escape(str(provenance.get("purpose", "")))
    baseline = run_baselines(dataset, output / "baseline")
    predictions, paired = [], []
    worst = None
    for row in rows:
        image, reference = read_sample(dataset, row)
        raw = predict(image)
        points, support, confidence = refine_detections(raw, predict(image, sigma=1.0))
        identity = row["image_id"]
        comparison = compare_columns(raw["xy"], points, reference, 2.0)
        paired.append({"image_id": identity, **{
            key.replace("gaussian", "refined"): value for key, value in comparison.items()
        }})
        f1 = localization_metrics(points, reference)["f1"]
        if worst is None or f1 < worst[-1]:
            worst = image, reference, points, support, identity, f1
        common = {"image_id": identity, "method": "raw_refined", "image_confidence": confidence}
        predictions.extend(
            [{**common, "x": x, "y": y, "confidence": value} for (x, y), value in zip(points, support)]
            or [{**common, "x": "", "y": "", "confidence": ""}]
        )
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "paired_columns.csv", paired)
    refined = evaluate(dataset, output / "predictions.csv", output / "refined", method="raw_refined")
    plot_failure(output, *worst)
    methods = baseline["methods"] | refined["methods"]
    table = []
    for name, result in methods.items():
        metrics = result["all_images"]
        error = metrics["mean_error_px"]
        table.append(
            f"<tr><th scope='row'>{escape(name)}</th><td>{metrics['f1']:.4f}</td>"
            f"<td>{'—' if error is None else format(error, '.4f')}</td>"
            f"<td>{metrics['tp']}</td><td>{metrics['fp']}</td><td>{metrics['fn']}</td></tr>"
        )
    image, f1 = worst[-2:]
    groups = len({row["group_id"] for row in rows})
    full_coverage = methods["raw_refined"]["selective"][-1]
    failures = round(full_coverage["accepted_failure_rate"] * full_coverage["accepted_images"])
    stressed = run_stress_audit(dataset, output / "stress", stress=True)
    perturbed = [row for row in stressed if row["condition"] != "original"]
    stress_failures = sum(row["f1"] < .8 for row in perturbed)
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can we trust the atoms?</title>
<style>
body{{font:1rem/1.6 system-ui,sans-serif;max-width:62rem;margin:2rem auto;padding:0 1rem;color:#172131}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.45rem;border-bottom:1px solid #bbb}}
img{{width:100%;height:auto}}a{{color:#184ea1}}
</style>
<main><h1>Can we trust the atoms?</h1>
<p>Atomic-column localization before and after Gaussian enhancement. Fixed CPU readouts, test split, and a 2 px matching radius.</p>
<p><strong>{dataset_name}</strong>. {purpose}</p>
<p>{len(rows)} test views across {groups} manifest groups. Raw refinement produced {failures} views with F1 below 0.8.</p>
<div style="overflow:auto"><table><thead><tr><th>Method</th><th>Pooled F1</th><th>Mean matched error (px)</th><th>Matched</th><th>Extra</th><th>Missed</th></tr></thead>
<tbody>{''.join(table)}</tbody></table></div>
<h2>Lowest-F1 refined view</h2><p>{escape(image)}, F1 {f1:.3f}. Colored points show raw–Gaussian agreement.</p>
<img src="worst_refined_image.png" alt="Raw STEM image with fitted references and Gaussian image with refined detections, missed references and extra detections">
<h2>Controlled stress</h2>
<p>{stress_failures} of {len(perturbed)} perturbed views have F1 below 0.8. Noise, row offsets and blur are applied to the same test images. Repeated views share a source and are dependent.</p>
<h2>Evidence files</h2><ul>
<li><a href="predictions.csv">Refined predictions in challenge format</a></li>
<li><a href="baseline/predictions.csv">Raw and Gaussian controls</a> and <a href="baseline/baseline.png">comparison plot</a></li>
<li><a href="refined/per_image.csv">Per-view metrics</a></li>
<li><a href="paired_columns.csv">Matched-column identity and displacement</a></li>
<li><a href="refined/selective.csv">Refined risk and coverage</a></li>
<li><a href="baseline/selective.csv">Control risk and coverage</a></li>
<li><a href="stress/risk_coverage.csv">Controlled stress risk and coverage</a></li>
</ul><p>Agreement is a ranking score. Its ability to reject failures can be measured on cohorts containing failures.</p>
<p>Python {escape(platform.python_version())}.</p></main></html>
"""
    (output / "index.html").write_text(report, encoding="utf-8")
    return output / "index.html"
