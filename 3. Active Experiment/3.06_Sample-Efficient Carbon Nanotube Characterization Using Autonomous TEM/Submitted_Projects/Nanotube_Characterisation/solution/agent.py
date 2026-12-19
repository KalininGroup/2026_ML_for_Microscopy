"""Run an autonomous TEM diameter experiment with the organizer's simulator."""
import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import time

import numpy as np

from measure import measure, measure_protocol, scout_targets
from physics import CTFWidthInverter, VisibilityModel, scherzer_defocus_nm
from prior import (correct_width, fit_mixture_prior, fit_prior, posterior_update,
                   predict_mixture_prior, predict_prior, reactor_log, reference_quantiles,
                   update)

DATA = Path(__file__).resolve().parents[3] / "repositories" / "cab-ucf" / "tem_cnt_data"


@dataclass(frozen=True)
class Optics:
    magnification: float
    exposure_s: float
    defocus_nm: float  # Krivanek sign: negative = underfocus (tem_sim convention)
    c2_dial: float
    voltage_v: float = 80_000.0  # acquire() sets ht from this value
    cs_mm: float = 1.0           # tem_sim lab6 objective Cs


SURVEY = Optics(6_000, 1.0, -4_000, 20.8)
# Literature-protocol measurement optics: extended Scherzer defocus at 80 kV,
# Cs = 1 mm (~-77.5 nm).  Voltage-dependent presets are built by choose_optics.
SCHERZER_DEFOCUS_NM = scherzer_defocus_nm(1.0, 80_000)
BALANCED = Optics(120_000, 1.5, SCHERZER_DEFOCUS_NM, 21.0)
THIN = Optics(170_000, 2.0, SCHERZER_DEFOCUS_NM, 21.0)
WIDE = Optics(85_000, 1.5, SCHERZER_DEFOCUS_NM, 21.0)
# Legacy recipes retained for --detector legacy comparisons.
LEGACY_BALANCED = Optics(120_000, 1.5, -42, 21.0)
LEGACY_THIN = Optics(170_000, 2.0, -28, 21.0)
LEGACY_WIDE = Optics(85_000, 1.5, -65, 21.0)


def scherzer_optics(optics, voltage_v=SURVEY.voltage_v, cs_mm=1.0):
    """Return measurement optics at the extended Scherzer defocus for V and Cs."""
    return replace(optics, defocus_nm=scherzer_defocus_nm(cs_mm, voltage_v),
                   voltage_v=float(voltage_v), cs_mm=float(cs_mm))


def choose_optics(distribution, retry, *, voltage_v=80_000.0, cs_mm=1.0,
                  detector="protocol"):
    legacy = detector == "legacy"
    if retry:
        base = LEGACY_WIDE if legacy else WIDE
    elif np.quantile(distribution, 0.30) < 1.6:
        base = LEGACY_THIN if legacy else THIN
    elif np.median(distribution) > 6.0:
        base = LEGACY_WIDE if legacy else WIDE
    else:
        base = LEGACY_BALANCED if legacy else BALANCED
    if legacy:
        return replace(base, voltage_v=float(voltage_v), cs_mm=float(cs_mm))
    return scherzer_optics(base, voltage_v, cs_mm)


def fields(seed, n, spacing):
    """Seeded coarse positions, starting at center and then spreading across the specimen."""
    rng = np.random.default_rng(seed)
    side = max(3, 2 * int(np.ceil(np.sqrt(n) / 2)) + 1)
    grid = (np.arange(side) - side // 2) * spacing
    points = np.array([(x, y) for x in grid for y in grid])
    rng.shuffle(points)
    center = np.linalg.norm(points, axis=1).argmin()
    points[[0, center]] = points[[center, 0]]
    return iter(points[:n])


def acquire(scope, xy, optics, offset=(0.0, 0.0)):
    if xy is not None:
        scope.set({"beam.blank": 1, "image.shift_x": 0.0, "image.shift_y": 0.0})
        scope.move_to(*xy, dt=0.1)
    scope.set({
        "mag": optics.magnification, "obj.focus": optics.defocus_nm * 1e-9,
        "beam.blank": 0, "mode": 0, "stem": 0, "ht": optics.voltage_v, "c2": optics.c2_dial,
        "image.shift_x": offset[0], "image.shift_y": offset[1],
    })
    return scope.acquire(optics.exposure_s)


def _physics_inverter(calibration):
    """Build the CTF inverter requested by a calibration dict (or None)."""
    if not calibration or not calibration.get("use_physics_widths"):
        return None
    return CTFWidthInverter(**(calibration.get("ctf") or {}))


def _reported_kwargs(calibration):
    """update() kwargs for the *reported* distribution from a calibration dict."""
    if not calibration:
        return {}
    kwargs = {k: calibration[k] for k in ("strength", "offset_nm", "confidence_floor")
              if k in calibration}
    if calibration.get("use_physics_widths"):
        kwargs["use_physics_widths"] = True
        if calibration.get("visibility") is not None:
            kwargs["visibility_model"] = calibration["visibility"]
        if calibration.get("length_bias"):
            kwargs["length_bias"] = True
        if calibration.get("max_visibility_weight") is not None:
            kwargs["max_visibility_weight"] = calibration["max_visibility_weight"]
        if calibration.get("weighting"):
            kwargs["weighting"] = calibration["weighting"]
        if calibration.get("min_ess_fraction") is not None:
            kwargs["min_ess_fraction"] = calibration["min_ess_fraction"]
        if calibration.get("field_mass_cap") is not None:
            kwargs["field_mass_cap"] = calibration["field_mass_cap"]
    return kwargs


def _calibrated_width(tube, calibration):
    """Reported width for one tube: physics width (if enabled) + legacy ramp."""
    if not calibration:
        return float(tube.diameter_nm)
    base = float(tube.physics_diameter_nm or tube.diameter_nm) \
        if calibration.get("use_physics_widths") else float(tube.diameter_nm)
    return float(correct_width(np.array([base]), calibration.get("offset_nm", 0.0))[0])


def experiment(scope, prior, *, policy, frames, seed, save_frames=None, calibration=None,
               survey=SURVEY, max_empty_surveys=None, min_expected_gain=0.0,
               posterior=None, detector="protocol", voltage_v=80_000.0, cs_mm=1.0):
    """Operator-only code. This function sees no specimen file or Truth object.

    ``max_empty_surveys`` caps consecutive surveys that nominate no target
    before the run returns the prior (review recommendation 3); ``None``
    disables the cap.  ``min_expected_gain`` stops early once two successive
    successful fields change the CDF by less than this per-quantile amount,
    i.e. when the expected gain per further frame is below the threshold.
    ``posterior`` (review recommendation 2), when given, is a callable
    ``observations -> quantile function`` used for the *reported* distribution
    instead of the CDF-blend ``update`` (the sigma / second-population
    Bayesian update).  Acquisition decisions still use the CDF-blend estimate.
    """
    elapsed_start = scope.t
    records, observations, measurements = [], [], []
    estimate = prior.copy()
    reported = estimate
    records.append((0.0, reported, 0, "prior", None))
    positions = fields(seed, frames, 1.45e-6 if policy == "active" else 0.65e-6)
    # Physics layer affects only the *reported* distribution; acquisition
    # decisions (estimate / stopping) keep using raw apparent diameters.
    inverter = _physics_inverter(calibration)
    reported_kwargs = _reported_kwargs(calibration)
    targets, detection_count, retries = [], 0, 0
    empty_surveys = 0
    for ix in range(1, frames + 1):
        offset = (0.0, 0.0)
        if policy == "active" and targets:
            event, xy, offset = "target", None, targets.pop(0)
            optics = choose_optics(estimate, retries > 0, voltage_v=voltage_v,
                                   cs_mm=cs_mm, detector=detector)
        elif policy == "active" and ix < frames:
            event, xy, optics = "survey", next(positions), replace(
                survey, voltage_v=float(voltage_v), cs_mm=float(cs_mm))
        else:
            base = LEGACY_BALANCED if detector == "legacy" else BALANCED
            optics = (replace(base, voltage_v=float(voltage_v), cs_mm=float(cs_mm))
                      if detector == "legacy" else
                      scherzer_optics(base, voltage_v, cs_mm))
            event, xy = "field", next(positions)
        frame = acquire(scope, xy, optics, offset)
        elapsed = scope.t - elapsed_start
        if event == "survey":
            targets = scout_targets(frame.data, frame.dx * 1e9)[:2]
            retries = 0
            # Cap wasted surveys: if the specimen keeps yielding no targets,
            # imaging is unlikely to help, so return the prior (rec 3).
            empty_surveys = empty_surveys + 1 if not targets else 0
            records.append((elapsed, reported, detection_count, event, optics))
            if save_frames is not None:
                np.savez_compressed(save_frames / f"frame-{ix:02}.npz", image=frame.data,
                                    pixel_nm=frame.dx * 1e9, elapsed_s=elapsed, event=event)
            if (max_empty_surveys is not None and policy == "active"
                    and empty_surveys >= max_empty_surveys):
                break
            continue
        else:
            measure_fn = measure_protocol if detector == "protocol" else measure
            tubes = measure_fn(frame.data, frame.dx * 1e9, optics=optics, physics=inverter)
            observations.append(tubes)
            detection_count += len(tubes)
            estimate = update(prior, observations)
            if posterior is not None:
                reported = posterior(observations)
            elif calibration:
                reported = update(prior, observations, **reported_kwargs)
            else:
                reported = estimate
            if tubes:
                targets = []  # new survey rather than measuring the same object twice
            else:
                retries += 1
            for tube in tubes:
                measurements.append({
                    "frame": ix, "time_s": elapsed, "pixel_nm": frame.dx * 1e9,
                    "stage_x_um": frame.console["obs.stage_x"] * 1e6,
                    "stage_y_um": frame.console["obs.stage_y"] * 1e6,
                    "shift_x_nm": offset[0] * 1e9, "shift_y_nm": offset[1] * 1e9,
                    "calibrated_diameter_nm": _calibrated_width(tube, calibration)
                    if calibration else "",
                    "used_in_distribution": not calibration or tube.confidence >= calibration["confidence_floor"],
                    **asdict(tube),
                })
        records.append((elapsed, reported, detection_count, event, optics))
        if save_frames is not None:
            np.savez_compressed(save_frames / f"frame-{ix:02}.npz", image=frame.data,
                                pixel_nm=frame.dx * 1e9, elapsed_s=elapsed, event=event)
        count = sum(bool(field) for field in observations)
        if policy == "active" and count >= 4 and detection_count >= 8 and all(observations[-2:]):
            # Only stop after two successive successful fields stabilize the CDF:
            # the expected gain per further frame has dropped below the threshold.
            q0, q1, q2 = (update(prior, observations[:k]) for k in (-2, -1, len(observations)))
            if max(np.abs(q1-q0).mean(), np.abs(q2-q1).mean()) < max(min_expected_gain, 0.08):
                break
    return reported, records, measurements


def open_specimen(path, n, seed):
    """Load the specimen into the simulator; pass only the operator API and log downstream."""
    import temtwin
    specimen = path.read_text()
    scope, _ = temtwin.open(f"{path.parent.name}-{path.stem}", samples=[specimen], n=n, seed=seed)
    return scope, reactor_log(specimen.splitlines()[0])


def write_csv(path, rows, columns):
    # ``extrasaction="ignore"`` drops dataclass fields not in ``columns`` (e.g.
    # the Optics ``voltage_v`` / ``cs_mm`` constants) instead of raising.
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=("train", "eval", "test"), default="eval")
    parser.add_argument("--samples", nargs="+", help="sample IDs, e.g. S4 S12 S19")
    parser.add_argument("--policies", nargs="+", choices=("active", "fixed", "prior"), default=["active", "fixed"])
    parser.add_argument("--frames", type=int, default=8, help="maximum frames per sample")
    parser.add_argument("--pixels", type=int, default=384)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--prior", choices=("mixture", "rbf"), default="mixture",
                        help="prior model: parametric mixture (default) or legacy RBF kernel")
    parser.add_argument("--update", choices=("cdf", "posterior"), default="cdf",
                        help="imaging update: CDF blend (default) or Bayesian sigma/2nd-population "
                             "posterior (rec 2; requires --prior mixture)")
    parser.add_argument("--max-empty-surveys", type=int, default=None,
                        help="return the prior after this many consecutive empty surveys")
    parser.add_argument("--min-expected-gain", type=float, default=0.0,
                        help="stop early when successive CDF updates change less than this (nm)")
    parser.add_argument("--calibration", type=Path, help="training-only width calibration JSON")
    parser.add_argument("--detector", choices=("protocol", "legacy"), default="protocol",
                        help="diameter detector: literature protocol (default) or legacy paired-fringe")
    parser.add_argument("--voltage-kv", type=float, choices=(80.0, 60.0), default=80.0,
                        help="accelerating voltage in kV (80 default, optional 60 kV)")
    parser.add_argument("--no-score", action="store_true", help="keep target specimen geometry out of scoring")
    args = parser.parse_args()
    if args.frames < 1 or args.pixels < 64:
        parser.error("use at least one frame and 64 detector pixels")
    paths = sorted((args.data / args.split).glob("S*.toml"), key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in paths if p.stem in args.samples]
        missing = set(args.samples) - {p.stem for p in paths}
        if missing:
            parser.error(f"unknown samples: {', '.join(sorted(missing))}")
    if not paths:
        parser.error(f"no specimens in {args.data / args.split}")
    if args.prior == "mixture":
        model = fit_mixture_prior(args.data / "train")
        predict = predict_mixture_prior
        print(f"Parametric-mixture prior training W1 = {model['train_w1_nm']:.3f} nm "
              f"(params: {model['params']})", flush=True)
    else:
        model = fit_prior(args.data / "train")
        predict = predict_prior
        print(f"RBF prior training leave-one-out W1 = {model['loo_w1_nm']:.3f} nm", flush=True)
    calibration = None
    if args.calibration:
        cfg = json.loads(args.calibration.read_text())
        calibration = {key: cfg[key] for key in ("strength", "offset_nm", "confidence_floor")}
        physics_cfg = cfg.get("physics") or {}
        if physics_cfg.get("use_physics_widths", cfg.get("use_physics_widths", False)):
            calibration["use_physics_widths"] = True
            calibration["ctf"] = physics_cfg.get("ctf", {})
            if physics_cfg.get("visibility", True):
                calibration["visibility"] = VisibilityModel(
                    **physics_cfg.get("visibility_params", {}))
            calibration["length_bias"] = bool(physics_cfg.get("length_bias", False))
            if physics_cfg.get("max_visibility_weight") is not None:
                calibration["max_visibility_weight"] = physics_cfg["max_visibility_weight"]
            for key in ("weighting", "min_ess_fraction", "field_mass_cap"):
                if physics_cfg.get(key) is not None:
                    calibration[key] = physics_cfg[key]
    args.out.mkdir(parents=True, exist_ok=True)
    trace, all_measurements, archives = [], [], {policy: {} for policy in args.policies}
    for path in paths:
        target = None if args.no_score else reference_quantiles(path)
        # This is the only specimen metadata available to the policy.
        with path.open() as stream:
            log = reactor_log(stream.readline())
        prior = predict(model, log)
        posterior_fn = None
        if args.update == "posterior":
            if args.prior != "mixture":
                parser.error("--update posterior requires --prior mixture")
            cfloor = calibration["confidence_floor"] if calibration else 0.5
            posterior_fn = (lambda obs, _log=log, _c=cfloor:
                            posterior_update(model, _log, obs, confidence_floor=_c))
        for policy in args.policies:
            t0 = time.monotonic()
            if policy == "prior":
                distribution, records, measured = prior, [(0, prior, 0, "prior", None)], []
            else:
                scope, _ = open_specimen(path, args.pixels, args.seed)
                save_frames = None
                if args.save_frames:
                    save_frames = args.out / policy / path.stem
                    save_frames.mkdir(parents=True, exist_ok=True)
                distribution, records, measured = experiment(
                    scope, prior, policy=policy, frames=args.frames, seed=args.seed,
                    save_frames=save_frames, calibration=calibration,
                    max_empty_surveys=args.max_empty_surveys,
                    min_expected_gain=args.min_expected_gain,
                    posterior=posterior_fn, detector=args.detector,
                    voltage_v=args.voltage_kv * 1000.0,
                )
            archives[policy][path.stem] = distribution
            for number, (elapsed, q, count, event, optics) in enumerate(records):
                trace.append(dict(sample=path.stem, policy=policy, frame=number, event=event,
                                  instrument_s=elapsed, detections=count,
                                  w1_nm="" if target is None else float(np.abs(q-target).mean()),
                                  **(asdict(optics) if optics else {})))
            for tube in measured:
                all_measurements.append({"sample": path.stem, "policy": policy, **tube})
            score = "" if target is None else f", W1 {trace[-1]['w1_nm']:.3f} nm"
            print(f"{path.stem:>3} {policy:6} {len(records)-1:2} frames, {records[-1][0]:5.1f} instrument s, "
                  f"{records[-1][2]:2} detections{score} ({time.monotonic()-t0:.1f} wall s)", flush=True)
            np.savez_compressed(args.out / f"{policy}.npz", **archives[policy])
            write_csv(args.out / "trace.csv", trace, ["sample", "policy", "frame", "event", "instrument_s",
                      "detections", "w1_nm", "magnification", "exposure_s", "defocus_nm", "c2_dial"])
            write_csv(args.out / "tubes.csv", all_measurements, ["sample", "policy", "frame", "time_s",
                       "pixel_nm", "stage_x_um", "stage_y_um", "shift_x_nm", "shift_y_nm", "diameter_nm",
                       "apparent_diameter_nm", "physics_diameter_nm", "ctf_correction_nm",
                       "detection_probability", "magnification", "defocus_nm", "exposure_s",
                       "calibrated_diameter_nm", "used_in_distribution", "visible_length_nm",
                       "length_censored", "confidence", "x_px", "y_px", "angle_deg",
                       "inner_diameter_nm", "outer_minima_diameter_nm", "fft_diameter_nm",
                       "background_ratio", "straight", "suspended", "fft_ok", "protocol"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
