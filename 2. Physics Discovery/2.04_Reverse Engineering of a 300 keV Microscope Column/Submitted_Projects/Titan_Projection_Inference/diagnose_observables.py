"""Fisher diagnostics for the observable sets actually used by the fit.

The organisers' identifiability reference analyses all twelve public model
observables.  The production estimator currently consumes only three or five
image-derived quantities.  This diagnostic computes the local Cramer--Rao
bound for those reduced sets as well, so the official ``well`` verdict is not
mistaken for a guarantee about the current estimator.  It includes common-noise
and extractor-noise sensitivity variants and records code/dependency
provenance.

The bounds are local at the nominal column.  They do not model angular branch
selection, the image-to-model envelope mapping, or the additional acquisition
conditions needed for all twelve official coordinates.

No hidden truth is read.  The only forward model is the organisers' public
``NominalModel`` helper.

Example::

    source activate.sh
    python diagnose_observables.py --level L1 \
        --output outputs/observable_fisher_L1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from mlm3.column_oracle.identifiability import NOISE, STEP, NominalModel
from mlm3.column_oracle.score import prior_sigma

import design
import fit

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass(frozen=True)
class ObservableSpec:
    """A subset of the public model's twelve observable coordinates."""

    name: str
    indices: tuple[int, ...]
    sigma: tuple[float, ...]
    description: str
    measurement_sigma: tuple[float, ...] | None = None
    measurement_units: tuple[str, ...] | None = None
    model_units: tuple[str, ...] | None = None
    noise_basis: str = "model coordinates"


def _fit_spec(which: str) -> ObservableSpec:
    """Build a diagnostic spec from the fit's active observable definition."""
    if which not in fit.OBSERVABLE_SETS:
        raise ValueError(f"unknown observable set {which!r}")
    names = tuple(fit.OBSERVABLE_SETS[which]["names"])
    indices = tuple(fit.MODEL_INDEX[name] for name in names)
    measurement_sigma = tuple(
        float(value) for value in fit.OBSERVABLE_SETS[which]["sigma"]
    )
    measurement_units = tuple(
        "deg" if name == "angle_deg" else
        "m" if name in ("beam_cam_x", "beam_cam_y") else "1"
        for name in names
    )
    model_units = tuple(
        "rad" if name == "angle_deg" else unit
        for name, unit in zip(names, measurement_units)
    )
    # The fit's observable sigmas use the measurement convention (the angle
    # is in degrees), while the public model stores radians.  Convert to model
    # coordinates before building the Fisher Jacobian.
    sigma = tuple(
        value / fit.MODEL_SCALE.get(name, 1.0)
        for name, value in zip(names, measurement_sigma)
    )
    return ObservableSpec(
        name=f"fit_{which}",
        indices=indices,
        sigma=sigma,
        measurement_sigma=measurement_sigma,
        measurement_units=measurement_units,
        model_units=model_units,
        noise_basis="fit.py effective weights",
        description=f"Current fit observable set {which!r}: {', '.join(names)}",
    )


def observable_specs(level: str = "L1", *,
                     centroid_sigma_m: float = 5.6e-6,
                     angle_floor_deg: float = 0.2) -> dict[str, ObservableSpec]:
    """Return official and current observable-set definitions.

    The five-observable mapping is deliberately labelled as an approximation:
    the image extractor estimates an envelope radius, while the public model
    coordinate used here is its log spot radius on the camera.  The purpose of
    the diagnostic is to expose the information lost by the reduced set, not
    to claim that these quantities are physically identical.

    Two sensitivity variants use the same five coordinates:
    ``official_noise`` applies the organisers' noise on those coordinates for
    an apples-to-apples observable-removal comparison;
    ``centroid_angle_sensitivity`` varies the centroid and angle floors.
    """
    if level != "L1":
        raise ValueError("the reduced-observable diagnostic currently supports L1 only")
    specs = {
        "fit_core": _fit_spec("core"),
        "fit_full": _fit_spec("full"),
    }
    full = specs["fit_full"]
    specs["fit_full"] = ObservableSpec(
        name=full.name,
        indices=full.indices,
        sigma=full.sigma,
        measurement_sigma=full.measurement_sigma,
        measurement_units=full.measurement_units,
        model_units=full.model_units,
        noise_basis=full.noise_basis,
        description=full.description + (
            " (approximate envelope-to-spot mapping; raw angle branches are not modelled)"
        ),
    )

    official = (
        NOISE["beam_cam_m"], NOISE["beam_cam_m"], NOISE["mag_rel"],
        NOISE["spot_rel"], NOISE["rotation_rad"],
    )
    specs["fit_full_official_noise"] = ObservableSpec(
        name="fit_full_official_noise",
        indices=full.indices,
        sigma=official,
        measurement_sigma=official,
        measurement_units=("m", "m", "1", "1", "rad"),
        model_units=("m", "m", "1", "1", "rad"),
        noise_basis="organisers' official noise on the same coordinates",
        description=(
            "Five current coordinates evaluated with the organisers' noise; "
            "isolates observable removal from noise-assumption changes"
        ),
    )

    empirical_measurement = (
        float(centroid_sigma_m), float(centroid_sigma_m),
        1.0e-3, 3.2e-3, float(angle_floor_deg),
    )
    empirical_model = (
        empirical_measurement[0], empirical_measurement[1], empirical_measurement[2],
        empirical_measurement[3], empirical_measurement[4] * np.pi / 180.0,
    )
    specs["fit_full_centroid_angle_sensitivity"] = ObservableSpec(
        name="fit_full_centroid_angle_sensitivity",
        indices=full.indices,
        sigma=empirical_model,
        measurement_sigma=empirical_measurement,
        measurement_units=("m", "m", "1", "1", "deg"),
        model_units=("m", "m", "1", "1", "rad"),
        noise_basis="extractor centroid/angle floors; fit weights retained for M and radius",
        description=(
            f"Sensitivity with {centroid_sigma_m:g} um centroid uncertainty and "
            f"the extractor's {angle_floor_deg:g} degree angle floor; "
            "magnification and radius keep fit.py weights"
        ),
    )
    return specs


def _apply_design(model: NominalModel, settings: Iterable[dict]) -> None:
    for setting in settings:
        model.reset()
        for name, value in (setting.get("lens") or {}).items():
            model.set_lens(name, value)
        for name, (x, y) in (setting.get("deflector") or {}).items():
            model.set_deflector(name, x, y)


def _model_observations(model: NominalModel, settings: list[dict],
                        indices: tuple[int, ...]) -> np.ndarray:
    values = []
    for setting in settings:
        _apply_design(model, [setting])
        observable, _ = model.observables()
        values.append(np.asarray(observable, dtype=float)[list(indices)])
    return np.asarray(values, dtype=float)


def _posterior_from_jacobian(jacobian: np.ndarray,
                             prior: np.ndarray) -> np.ndarray:
    """Posterior standard deviations in parameter units.

    ``jacobian`` must already be divided by the observation sigmas.
    """
    precision = jacobian.T @ jacobian + np.diag(1.0 / np.square(prior))
    covariance = np.linalg.inv(precision)
    return np.sqrt(np.clip(np.diag(covariance), 0.0, None))


def subset_fisher(level: str, spec: ObservableSpec,
                   settings: list[dict] | None = None) -> dict[str, Any]:
    """Compute the prior-regularised local Fisher bound for one subset."""
    settings = settings if settings is not None else design.reference_design(level, rich=True)
    model = NominalModel(level)
    model.set_params({})
    keys = sorted(model.base)
    prior = np.asarray([
        prior_sigma(key, model.public_nominal[element])
        for element, key in keys
    ], dtype=float)

    y0 = _model_observations(model, settings, spec.indices)
    jacobian = np.empty((y0.size, len(keys)), dtype=float)
    for column, key in enumerate(keys):
        step = float(STEP[key[1]])
        model.set_params({key: model.base[key] + step})
        yp = _model_observations(model, settings, spec.indices)
        model.set_params({key: model.base[key] - step})
        ym = _model_observations(model, settings, spec.indices)
        model.set_params({key: model.base[key]})
        jacobian[:, column] = ((yp - ym) / (2.0 * step)).ravel()

    sigma = np.tile(np.asarray(spec.sigma, dtype=float), len(settings))
    flat_y = y0.ravel()
    row_finite = (
        np.isfinite(flat_y)
        & np.isfinite(jacobian).all(axis=1)
        & np.isfinite(sigma)
    )
    if not row_finite.any():
        raise ValueError(f"no finite observations/Jacobian rows for {spec.name}")
    used_rows = np.nonzero(row_finite)[0]
    used_settings = len(set((used_rows // len(spec.indices)).tolist()))
    jacobian = jacobian[row_finite]
    sigma = sigma[row_finite]
    std = _posterior_from_jacobian(jacobian / sigma[:, None], prior)
    ratios = std / prior
    rows = []
    for key, sigma_prior, ratio in zip(keys, prior, ratios):
        rows.append({
            "parameter": f"{key[0]}.{key[1]}",
            "crb": float(sigma_prior * ratio),
            "posterior_sd": float(sigma_prior * ratio),
            "prior": float(sigma_prior),
            "ratio": float(ratio),
            "verdict": "well" if ratio < 0.1 else "coarse" if ratio < 0.5 else "not",
        })
    return {
        "name": spec.name,
        "description": spec.description,
        "noise_basis": spec.noise_basis,
        "model_indices": list(spec.indices),
        "sigma_model": list(spec.sigma),
        "model_units": list(spec.model_units or spec.measurement_units or ()),
        "sigma_measurement": list(spec.measurement_sigma or spec.sigma),
        "measurement_units": list(spec.measurement_units or spec.model_units or ()),
        "n_settings": int(len(settings)),
        "n_settings_used": int(used_settings),
        "n_observables": int(row_finite.sum()),
        "rows": rows,
        "mean_ratio": float(np.mean(ratios)),
        "median_ratio": float(np.median(ratios)),
        "max_ratio": float(np.max(ratios)),
        "verdicts": {
            verdict: sum(row["verdict"] == verdict for row in rows)
            for verdict in ("well", "coarse", "not")
        },
    }


def official_fisher(level: str) -> dict[str, Any]:
    """The organisers' complete twelve-observable Fisher analysis."""
    result = design.run_analysis(level, rich=True, verbose=False)
    for row in result["rows"]:
        row["posterior_sd"] = row["crb"]
    ratios = np.asarray([row["ratio"] for row in result["rows"]], dtype=float)
    result["name"] = "official_12"
    result["description"] = (
        "Organisers' idealised complete public-model observable set; some "
        "coordinates require specimen-out or diffraction conditions and are not "
        "all measured by the current one-image-per-setting plan"
    )
    result["mean_ratio"] = float(np.mean(ratios))
    result["median_ratio"] = float(np.median(ratios))
    result["max_ratio"] = float(np.max(ratios))
    result["verdicts"] = {
        verdict: sum(row["verdict"] == verdict for row in result["rows"])
        for verdict in ("well", "coarse", "not")
    }
    return result


def _git_state(path: Path, *, include_diff: bool = True) -> dict[str, Any]:
    """Return commit and optionally hashed dirty state for a checkout."""
    def git(*args: str, text: bool = True) -> bytes | str:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            capture_output=True, text=text, timeout=10, check=False,
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        status = git("status", "--porcelain")
        tracked_diff = git("diff", "--binary", "HEAD", text=False)
        untracked = git("ls-files", "--others", "--exclude-standard")
        def digest(value: bytes | str) -> str:
            payload = value.encode() if isinstance(value, str) else value
            return hashlib.sha256(payload).hexdigest()

        state = {
            "path": str(path),
            "commit": commit or None,
            "dirty": bool(status.strip()),
        }
        if include_diff:
            state.update({
                "tracked_diff_sha256": digest(tracked_diff),
                "untracked_paths_sha256": digest(untracked),
                "status_sha256": digest(status),
            })
        return state
    except Exception:                                    # pragma: no cover
        return {"path": str(path), "commit": None, "dirty": None}


def _combined_files_hash(base: Path, paths: list[Path]) -> str:
    """Hash a set of files together with their stable relative paths."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: str(item.relative_to(base))):
        digest.update(str(path.relative_to(base)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _provenance() -> dict[str, Any]:
    """Record code, dependency and runtime provenance without timestamps."""
    root = Path(__file__).resolve().parent
    workspace = root.parent
    dependencies = {
        "MLM3_Challenges": Path(os.environ.get(
            "MLM3_CHALLENGES", str(workspace / "MLM3_Challenges"))),
        "EDMORE": Path(os.environ.get(
            "EDMORE", str(workspace / "EDMORE"))),
    }
    source_files = {}
    for name in ("diagnose_observables.py", "fit.py", "design.py"):
        path = root / name
        source_files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    mlm3_root = dependencies["MLM3_Challenges"]
    edmore_root = dependencies["EDMORE"]
    numerical_dependencies = {
        "MLM3_column_oracle": _combined_files_hash(mlm3_root, [
            mlm3_root / "mlm3" / "column_oracle" / name
            for name in ("identifiability.py", "oracle.py", "score.py")
        ]),
        "EDMORE_column_oracle": _combined_files_hash(edmore_root, [
            edmore_root / "vendor" / "talos-twin" / "tem_twin3" / "column_oracle" / name
            for name in ("identifiability.py", "oracle.py", "score.py")
        ]),
        "EDMORE_emtwin_python_tree": _combined_files_hash(
            edmore_root / "vendor" / "emtwin",
            list((edmore_root / "vendor" / "emtwin").rglob("*.py")),
        ),
    }
    design_payload = json.dumps(
        design.reference_design("L1", rich=True), sort_keys=True, separators=(",", ":")
    ).encode()
    reference_path = root / "reference" / "identifiability_L1.json"
    return {
        "code": _git_state(root, include_diff=False),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_file_sha256": source_files,
        "reference_design_sha256": hashlib.sha256(design_payload).hexdigest(),
        "reference_analysis_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "dependencies": {
            name: _git_state(path) for name, path in dependencies.items()
        },
        "numerical_dependency_sha256": numerical_dependencies,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def diagnose(level: str = "L1") -> dict[str, Any]:
    """Compare the official and current observable sets."""
    analyses = {"official_12": official_fisher(level)}
    specs = observable_specs(level)
    for name, spec in specs.items():
        analyses[name] = subset_fisher(level, spec)
    return {
        "schema_version": 2,
        "level": level,
        "note": (
            "Local prior-regularised Fisher bounds at the nominal column, not "
            "score predictions. The official 12-coordinate analysis is an "
            "idealised multi-condition analysis. Reduced-set angle branches, "
            "the image-centroid/chief-ray mapping, and the image-to-model "
            "envelope mapping are not modelled."
        ),
        "provenance": _provenance(),
        "observable_sets": {
            name: {
                "model_indices": list(spec.indices),
                "sigma_model": list(spec.sigma),
                "model_units": list(spec.model_units or spec.measurement_units or ()),
                "sigma_measurement": list(spec.measurement_sigma or spec.sigma),
                "measurement_units": list(spec.measurement_units or spec.model_units or ()),
                "noise_basis": spec.noise_basis,
                "description": spec.description,
            }
            for name, spec in specs.items()
        },
        "analyses": analyses,
    }


def _jsonable(value: Any) -> Any:
    """Convert NumPy containers returned by the official Fisher helper."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", default="L1", choices=("L1",))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    result = diagnose(args.level)
    output = args.output or OUTPUT_DIR / f"observable_fisher_{args.level}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=_jsonable) + "\n")

    for name, analysis in result["analyses"].items():
        print(
            f"{name:12s}: mean ratio={analysis['mean_ratio']:.6g}  "
            f"max={analysis['max_ratio']:.6g}  {analysis['verdicts']}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
