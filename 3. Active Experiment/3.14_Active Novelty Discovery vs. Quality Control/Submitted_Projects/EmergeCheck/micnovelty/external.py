"""Frozen transfer check on the public Agar et al. PZT BEPS field (Zenodo 1482091)."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import pickle
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .agent import ObservationScorer, run_policy
from .benchmark import Case, annotate_and_score, _write_rows
from .models import ACCEPT, REJECT, train_models
from .report import _plot_setup, _save
from .signals import CycleGeometry
from .simulator import FAMILIES, PRESETS, distort, load_scene, rng_for


DOI = "10.5281/zenodo.1482091"
URL = "https://zenodo.org/records/1482091/files/Data.mat?download=1"
MD5 = "fd5ef3a9c0dea46f2e40ff8e7cb2a90d"
FILENAME = "pzt-1482091-Data.mat"
STRESS = (*FAMILIES, "drift", "drift_step", "drift_smooth")
SEEDS = tuple(range(6210, 6230))
BUDGET = 200
EXTERNAL_RULES = {
    "input": ["Loopdata_mixed", "Voltagedata_mixed"],
    "primary_reference": "Acosarea_mixed P97 four-connected component size >= 4",
    "secondary_reference": "absolute AcoscentV_mixed P97 four-connected component size >= 4",
    "shape": [60, 60, 96], "covariates": "coordinates only",
    "quality_cuts": [ACCEPT, REJECT], "calibration": "three PTO simulator maps, never the external PZT field",
    "scenarios": ["replay", "external_mixed"], "seed_order": list(SEEDS), "budget": BUDGET,
    "injection": "10% transient, independent by pixel and attempt; sampled from all seven families",
}


def _verified_file(path):
    with path.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("External Data.mat does not match the published Zenodo checksum")
        stream.seek(0)
        return file_digest(stream, "sha256").hexdigest()


def download(path):
    """Optional explicit source retrieval, with published checksum verification."""
    path = Path(path)
    if path.is_file():
        _verified_file(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with urlopen(URL, timeout=60) as response, partial.open("wb") as sink:
        while chunk := response.read(1024 * 1024):
            sink.write(chunk)
    _verified_file(partial)
    partial.replace(path)
    return path


@dataclass
class ExternalField:
    cube: np.ndarray
    geometry: CycleGeometry
    regions: np.ndarray
    switch_regions: np.ndarray


def load_external(path):
    fingerprint = _verified_file(path)
    names = (*EXTERNAL_RULES["input"], "Acosarea_mixed", "AcoscentV_mixed")
    data = loadmat(path, variable_names=names)
    cube = np.asarray(data["Loopdata_mixed"], dtype=float)
    voltage = data["Voltagedata_mixed"].ravel()
    if list(cube.shape) != EXTERNAL_RULES["shape"] or len(voltage) != cube.shape[-1]:
        raise ValueError("Unexpected PZT data axes")
    geometry = CycleGeometry(voltage, allow_single_peak_cycle=True)
    valid = np.all(np.isfinite(cube), axis=-1)
    reference = []
    for name in names[2:]:
        image = np.asarray(data[name], dtype=float)
        if image.shape != valid.shape:
            raise ValueError(f"Wrong shape for {name}")
        values = np.abs(image)
        finite = valid & np.isfinite(values)
        if not np.any(finite):
            raise ValueError(f"No usable pixels in {name}")
        cut = np.quantile(values[finite], .97)
        reference.append(CycleGeometry._connected(finite & (values >= cut)))
    return ExternalField(cube, geometry, *reference), fingerprint


class ExternalReplay:
    def __init__(self, field, scenario, seed, truth):
        self.field = field
        self.scenario = scenario
        self.seed = seed
        self.truth = truth
        self.attempts = {}

    def scan_image(self, channel):
        if channel != "image":
            raise ValueError("PZT transfer uses coordinates without an image covariate")
        return np.zeros(self.field.cube.shape[:2])

    def spectroscopy(self, x, y, units="px"):
        if units != "px":
            raise ValueError("The external adapter expects column and row indices")
        attempt = self.attempts.get((y, x), 0) + 1
        self.attempts[y, x] = attempt
        signal = self.field.cube[y, x].copy()
        fault = "none"
        if self.scenario == "external_mixed" and np.all(np.isfinite(signal)):
            rng = rng_for("pzt-external", self.seed, y, x, attempt)
            fault = str(rng.choice(STRESS)) if rng.uniform() < .10 else "none"
            signal = distort(signal, fault, rng)
        self.truth.append((y, x, attempt, fault))
        return self.field.geometry.voltage.copy(), signal


def _quality_panel(field, models):
    positions = np.argwhere(np.all(np.isfinite(field.cube), axis=-1))
    rng = rng_for("pzt-external-panel")
    chosen = positions[rng.choice(len(positions), size=min(480, len(positions)), replace=False)]
    metrics = []
    for version, model in models.items():
        clean = np.stack([model.features(field.geometry, field.cube[r, c])
                          for r, c in chosen])
        clean_q, _ = model.predict_many(clean)
        for family in STRESS:
            altered = []
            for r, c in chosen:
                perturbation = rng_for("pzt-external-panel", family, r, c)
                y = distort(field.cube[r, c], family, perturbation)
                altered.append(model.features(field.geometry, y))
            injected_q, _ = model.predict_many(np.stack(altered))
            count = len(chosen)
            metrics.append({
                "model": version, "injection_family": family, "matched_positions": count,
                "average_precision_at_10pct": float(average_precision_score(
                    np.repeat([0, 1], count), np.r_[clean_q, injected_q],
                    sample_weight=np.repeat([.90, .10], count))),
                "unmodified_retained": float((clean_q < ACCEPT).mean()),
                "injected_retained": float((injected_q < ACCEPT).mean()),
                "injected_rejected": float((injected_q >= REJECT).mean()),
                "injected_abstained": float(((injected_q >= ACCEPT) & (injected_q < REJECT)).mean()),
            })
    return metrics


def run_external(path, output, selection_path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if selection["publication_status"] != "simulator_replay":
        raise ValueError("Select a default policy from the complete simulator revision first")
    policy = selection["default_policy"]
    if policy not in {
        "gp_qc", "gp_revised_qc", "maximin", "gp_revised_threshold", "gp_revised_selective",
        "gp_diverse", "gp_diverse_threshold", "gp_diverse_selective",
    }:
        raise ValueError("The recorded simulator policy is outside the frozen external comparison")
    aliased = {"gp_revised_qc": "gp_qc", "gp_revised_threshold": "gp_threshold_repeat",
               "gp_revised_selective": "gp_selective"}.get(policy, policy)
    with threadpool_limits(limits=1):
        development = [load_scene(preset) for preset in PRESETS]
        models = {name: train_models(development, objective="opening", drift=flag)
                  for name, flag in (("previous", False), ("drift-aware", True))}
        frozen = {
            **EXTERNAL_RULES, "source": DOI, "reported_policy": policy,
            "model_sha256": {name: sha256(pickle.dumps(model, protocol=5)).hexdigest()
                             for name, model in models.items()},
            "development_maps": {scene.name: scene.dataset_sha256 for scene in development},
            "source_path_basename": Path(path).name,
        }
        (output / "protocol.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
        field, fingerprint = load_external(Path(path))
        panel = _quality_panel(field, models)
        selected_model = models["previous" if policy == "gp_qc" else "drift-aware"]
        summaries, log = [], []
        for scenario in EXTERNAL_RULES["scenarios"]:
            for seed in SEEDS:
                scorer = ObservationScorer(selected_model, allow_single_peak_cycle=True)
                case = Case("PZT-mixed-1482091", scenario, seed, BUDGET, 20)
                for label, active_policy in (("selected", aliased), ("maximin", "maximin"),
                                             ("ungated_gp", "gp_naive")):
                    truth = []
                    actions = run_policy(ExternalReplay(field, scenario, seed, truth), selected_model, active_policy,
                                         seed, budget=BUDGET, max_repeats=0 if scenario == "replay" else 20,
                                         scorer=scorer)
                    stats = annotate_and_score(case, label, actions, truth, field.regions, field.switch_regions)
                    summaries.append(stats)
                    log.extend(actions)
    _write_rows(output / "quality_metrics.csv", panel)
    _write_rows(output / "episodes.csv", summaries)
    _write_rows(output / "calls.csv.gz", log)
    report = {
        **frozen, "external_sha256": fingerprint, "published_md5": MD5,
        "spatial_observations": int(np.prod(field.regions.shape)),
        "finite_observations": int(np.all(np.isfinite(field.cube), axis=-1).sum()),
        "reference_regions": int(field.regions.max()), "secondary_regions": int(field.switch_regions.max()),
        "native_remeasurements_available": False, "episodes": len(summaries),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _report(output, summaries, panel, field, report)
    return report


def _report(output, summaries, panel, field, manifest):
    means = []
    for scene in EXTERNAL_RULES["scenarios"]:
        for label in ("ungated_gp", "maximin", "selected"):
            cohort = [r for r in summaries if r["scenario"] == scene and r["policy"] == label]
            means.append({"scenario": scene, "arm": label, **{
                key: float(np.mean([r[key] for r in cohort])) for key in (
                    "discovery_auc", "fraction_discovered", "switch_discovery_auc", "accepted_artifacts"
                )
            }})
    _write_rows(output / "means.csv", means)
    lines = [
        "# External PZT transfer · 10.5281/zenodo.1482091", "",
        f"Simulator-selected policy **{manifest['reported_policy']}**, fitted on PTO before scoring PZT. "
        f"The 60 × 60 field supplies {manifest['reference_regions']} opening-reference regions and "
        f"{manifest['secondary_regions']} switching-center regions.", "",
        "Coordinate-only comparison across 20 paired seeds in one external field. Reference maps are "
        "published derived observables. The faults are injected and no real remediations are available.", "",
        "| Scenario | Arm | Opening AUC | Final opening fraction | Center AUC | Accepted artifacts |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in means:
        lines.append(f"| {row['scenario']} | {row['arm']} | {row['discovery_auc']:.3f} | "
                     f"{row['fraction_discovered']:.3f} | {row['switch_discovery_auc']:.3f} | "
                     f"{row['accepted_artifacts']:.2f} |")
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt = _plot_setup()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    left.imshow(field.regions > 0, cmap="Greens", interpolation="nearest")
    left.contour(field.switch_regions > 0, levels=[.5], colors=["#86509e"], linewidths=1.25)
    left.set(title="External references from published observables", xlabel="Column", ylabel="Row")
    left.text(.02, .02, "Green · opening     Purple · center", transform=left.transAxes,
              fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
    x = np.arange(len(STRESS))
    for version, shift, color in (("previous", -.18, "#bb6943"), ("drift-aware", .18, "#087954")):
        values = [100 * r["injected_retained"] for r in panel if r["model"] == version]
        right.bar(x + shift, values, width=.34, color=color, label=version)
    right.set_xticks(x, [f.replace("_", "\n") for f in STRESS], fontsize=8)
    right.set(title="PZT transfer · injected faults", ylabel="Corrupted readings accepted (%)")
    right.legend(frameon=False)
    _save(fig, output, "external_transfer")
    plt.close(fig)
