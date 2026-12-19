"""Validate the literature protocol against the legacy detector on training specimens.

Each training specimen is opened in the simulator.  A low-magnification survey
sets the stage reference; up to ``--frames`` target fields are then acquired at
high magnification and Scherzer defocus by shifting the image to ground-truth
tube segments inside the survey field (no stage travel between targets).
Both detectors (``measure.measure`` and ``measure.measure_protocol``) are run on
the *same* camera frames.  Every detection is matched geometrically to a
simulator ``truth.tubes`` segment and its reported diameter (outer for the
protocol; the single legacy diameter for the old detector) is compared with
the true outer and true inner tube diameters.

This is an offline detector-accuracy validation (it uses truth to choose
targets and to match detections); it is not an end-to-end scoring run.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from agent import DATA, SURVEY, acquire, choose_optics
from measure import measure, measure_protocol
from prior import fit_mixture_prior, predict_mixture_prior, reactor_log
from physics import scherzer_defocus_nm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = DATA if (DATA / "train").is_dir() else Path.home() / "repositories/cab-ucf/tem_cnt_data"
DEFAULT_OUT = ROOT / "output" / "results_data" / "protocol_validation.json"
DEFAULT_CSV = ROOT / "output" / "results_data" / "protocol_validation.csv"
NM = 1e9


def match(tube, center, half, segments):
    """Geometric match of a detection to the nearest compatible truth segment.

    Same position/angle criteria as ``calibrate.match`` but also returns the
    true inner diameter, bundle id and segment id.
    """
    position = center - half + (np.array([tube.x_px, tube.y_px]) + 0.5) * tube.pixel_nm * 1e-9
    angle = np.deg2rad(tube.angle_deg)
    direction = np.array([np.cos(angle), np.sin(angle)])
    best = None
    for seg in segments:
        a, b = np.array(seg["a"])[:2], np.array(seg["b"])[:2]
        vector = b - a
        length = np.linalg.norm(vector)
        if length == 0 or abs(vector @ direction / length) < np.cos(np.deg2rad(22)):
            continue
        frac = np.clip((position - a) @ vector / length**2, 0, 1)
        error_nm = float(np.linalg.norm(position - a - frac * vector) * NM)
        outer_nm = float(seg["outer"]) * NM
        if error_nm < max(0.9, 0.28 * outer_nm) and (best is None or error_nm < best["distance_nm"]):
            best = {
                "id": int(seg["id"]), "strand": int(seg["strand"]),
                "bundle": int(seg["bundle"]), "walls": int(len(seg["walls"])),
                "distance_nm": error_nm,
                "true_outer_nm": outer_nm,
                "true_inner_nm": float(seg["inner"]) * NM,
            }
    return best


def choose_targets(truth, center, half, count, max_shift_nm=560.0, min_sep_nm=80.0):
    """Pick up to ``count`` well-separated tube segments near the survey centre."""
    x0, y0 = center[0] - half, center[1] - half
    x1, y1 = center[0] + half, center[1] + half
    segments = truth.tubes(x0, y0, x1, y1)
    candidates = []
    for seg in segments:
        a, b = np.array(seg["a"])[:2], np.array(seg["b"])[:2]
        mid = 0.5 * (a + b)
        off = mid - np.asarray(center)
        radius_nm = float(np.hypot(*off) * NM)
        if radius_nm > max_shift_nm:
            continue
        if np.linalg.norm(b - a) * NM < 6.0:
            continue
        candidates.append((radius_nm, int(seg["id"]), int(seg["strand"]),
                           int(seg["bundle"]), float(seg["outer"]) * NM, mid))
    candidates.sort(key=lambda item: (item[0], item[1]))
    chosen = []
    used_strands = set()
    # First pass: prefer distinct strands and distinct rounded diameters.
    used_round = set()
    for allow_same in (False, True):
        for cand in candidates:
            if len(chosen) >= count:
                break
            radius_nm, seg_id, strand, bundle, outer_nm, mid = cand
            if not allow_same:
                if strand in used_strands or round(outer_nm, 1) in used_round:
                    continue
            if any(np.linalg.norm(mid - old[5]) * NM < min_sep_nm for old in chosen):
                continue
            chosen.append(cand)
            used_strands.add(strand)
            used_round.add(round(outer_nm, 1))
        if len(chosen) >= count:
            break
    return chosen


def find_survey_center(truth, half, frames, max_shift_nm, spacing_nm=1200.0, rings=3):
    """Pick the nearest survey-field centre that sees the most target tubes.

    Some specimens (especially low-density ones or fields landing in a hole)
    have no tube in the field at stage origin.  Query small survey-sized
    rectangles around a coarse grid of candidate centres with the truth API
    (a cheap spatial query, no rendering) and move the stage once to the best
    nearby field.
    """
    spacing = spacing_nm * 1e-9
    offsets = []
    for ix in range(-rings, rings + 1):
        for iy in range(-rings, rings + 1):
            offsets.append((ix * spacing, iy * spacing))
    offsets.sort(key=lambda o: (o[0] ** 2 + o[1] ** 2, abs(o[0]), abs(o[1])))
    best_center, best_targets = None, []
    for ox, oy in offsets:
        center = np.array([ox, oy])
        targets = choose_targets(truth, center, half, frames,
                                 max_shift_nm=max_shift_nm, min_sep_nm=70.0)
        if len(targets) > len(best_targets):
            best_center, best_targets = center, targets
        if len(best_targets) >= frames:
            break
    if best_center is None:
        best_center = np.zeros(2)
    return best_center

def summarize_detector(records, name):
    dets = [r for r in records if r["detector"] == name]
    matched = [r for r in dets if r["matched"]]
    out = {
        "detections": len(dets),
        "matched": len(matched),
        "unmatched": len(dets) - len(matched),
        "match_rate": round(len(matched) / len(dets), 4) if dets else None,
    }
    for label, key in (("outer", "outer_error_nm"), ("inner", "inner_error_nm")):
        errs = np.asarray([r[key] for r in matched if r[key] is not None], dtype=float)
        if len(errs):
            out[label] = {
                "n": int(len(errs)),
                "bias_nm": round(float(np.mean(errs)), 4),
                "median_bias_nm": round(float(np.median(errs)), 4),
                "mae_nm": round(float(np.mean(np.abs(errs))), 4),
                "rmse_nm": round(float(np.sqrt(np.mean(errs**2))), 4),
                "median_abs_error_nm": round(float(np.median(np.abs(errs))), 4),
            }
        else:
            out[label] = {"n": 0, "bias_nm": None, "mae_nm": None}
    return out


def summarize_checks(records):
    proto = [r for r in records if r["detector"] == "protocol"]
    matched = [r for r in proto if r["matched"]]
    checks = {}
    for key in ("straight", "fft_ok", "suspended"):
        vals = [bool(r[key]) for r in matched]
        checks[key] = {
            "n": len(vals),
            "passed": int(sum(vals)),
            "rate": round(float(np.mean(vals)), 4) if vals else None,
        }
    all_ok = [bool(r["straight"] and r["fft_ok"] and r["suspended"]) for r in matched]
    checks["all_three"] = {
        "n": len(all_ok), "passed": int(sum(all_ok)),
        "rate": round(float(np.mean(all_ok)), 4) if all_ok else None,
    }
    conf = [float(r["confidence"]) for r in matched]
    checks["confidence"] = {
        "n": len(conf),
        "mean": round(float(np.mean(conf)), 4) if conf else None,
    }
    return checks


def by_diameter_bins(records, detector):
    bins = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 100.0)]
    result = {}
    det = [r for r in records if r["detector"] == detector and r["matched"]]
    for lo, hi in bins:
        rows = [r for r in det if lo <= r["true_outer_nm"] < hi]
        item = {"n": len(rows)}
        for label, key in (("outer", "outer_error_nm"), ("inner", "inner_error_nm")):
            errs = np.asarray([r[key] for r in rows if r[key] is not None], dtype=float)
            if len(errs):
                item[label] = {
                    "bias_nm": round(float(np.mean(errs)), 4),
                    "mae_nm": round(float(np.mean(np.abs(errs))), 4),
                }
            else:
                item[label] = {"bias_nm": None, "mae_nm": None}
        result[f"{lo:g}-{hi:g}nm"] = item
    return result


def run(args):
    try:
        import temtwin
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise SystemExit(f"temtwin is required to run validation: {exc}")
    data = args.data
    train_paths = sorted((data / "train").glob("S*.toml"), key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in train_paths if p.stem in set(args.samples)]
        missing = set(args.samples) - {p.stem for p in paths}
        if missing:
            raise SystemExit(f"unknown training samples: {', '.join(sorted(missing))}")
    else:
        paths = train_paths
    if not paths:
        raise SystemExit(f"no training specimens in {data / 'train'}")

    model = fit_mixture_prior(data / "train")
    cs_mm = 1.0
    voltage_v = float(args.voltage_kv) * 1000.0
    records, frames_meta = [], []
    t_start = time.monotonic()
    for idx, path in enumerate(paths, 1):
        specimen = path.read_text()
        scope, truth = temtwin.open(f"train-{path.stem}", samples=[specimen],
                                    n=args.pixels, seed=args.seed)
        prior = predict_mixture_prior(model, reactor_log(specimen.splitlines()[0]))
        optics = choose_optics(prior, False, voltage_v=voltage_v, cs_mm=cs_mm,
                               detector="protocol")
        # A voltage-dependent Scherzer preset is part of the protocol.
        optics = replace(optics, defocus_nm=scherzer_defocus_nm(cs_mm, voltage_v),
                         voltage_v=voltage_v, cs_mm=cs_mm)
        survey_half = args.pixels * (20e-6 / SURVEY.magnification) / 2.0
        survey_center = find_survey_center(truth, survey_half, args.frames,
                                          args.max_shift_nm)
        survey_frame = acquire(scope, (float(survey_center[0]), float(survey_center[1])),
                               SURVEY)
        obs = truth.obs()
        base = np.array([obs["obs.view_x"], obs["obs.view_y"]])
        survey_half = survey_frame.data.shape[0] * survey_frame.dx / 2.0
        targets = choose_targets(truth, base, survey_half, args.frames,
                                 max_shift_nm=args.max_shift_nm, min_sep_nm=70.0)
        specimen_rows = []
        for frame_idx, cand in enumerate(targets, 1):
            mid = cand[5]
            offset = (float(mid[0] - base[0]), float(mid[1] - base[1]))
            frame = acquire(scope, None, optics, offset)
            obs = truth.obs()
            center = np.array([obs["obs.view_x"], obs["obs.view_y"]])
            # Update the unshifted stage+drift reference using this readout.
            base = center - np.asarray(offset)
            half = np.array(frame.data.shape[1] * frame.dx / 2.0)
            x0, y0 = center[0] - half, center[1] - half
            segments = truth.tubes(x0, y0, center[0] + half, center[1] + half)
            pixel_nm = frame.dx * NM
            detection_sets = {
                "legacy": measure(frame.data, pixel_nm, optics=optics),
                "protocol": measure_protocol(frame.data, pixel_nm, optics=optics),
            }
            frame_record = {
                "sample": path.stem, "frame": frame_idx,
                "target_strand": int(cand[2]), "target_bundle": int(cand[3]),
                "target_outer_nm": float(cand[4]),
                "magnification": float(optics.magnification),
                "defocus_nm": float(optics.defocus_nm),
                "pixel_nm": float(pixel_nm),
                "n_truth_segments": len(segments),
                "detections": {k: len(v) for k, v in detection_sets.items()},
                "matched": {k: 0 for k in detection_sets},
            }
            for detector, tubes in detection_sets.items():
                for tube in tubes:
                    paired = match(tube, center, half, segments)
                    row = {
                        "sample": path.stem, "frame": frame_idx, "detector": detector,
                        "sample_frame": f"{path.stem}-{frame_idx}",
                        "pixel_nm": float(pixel_nm),
                        "magnification": float(optics.magnification),
                        "defocus_nm": float(optics.defocus_nm),
                        "measured_nm": float(tube.diameter_nm),
                        "measured_inner_nm": (float(tube.inner_diameter_nm)
                                              if detector == "protocol" else None),
                        "confidence": float(tube.confidence),
                        "visible_length_nm": float(tube.visible_length_nm),
                        "angle_deg": float(tube.angle_deg),
                        "x_px": float(tube.x_px), "y_px": float(tube.y_px),
                        "matched": bool(paired),
                        "distance_nm": paired["distance_nm"] if paired else None,
                        "truth_id": paired["id"] if paired else None,
                        "truth_strand": paired["strand"] if paired else None,
                        "truth_bundle": paired["bundle"] if paired else None,
                        "truth_walls": paired["walls"] if paired else None,
                        "true_outer_nm": paired["true_outer_nm"] if paired else None,
                        "true_inner_nm": paired["true_inner_nm"] if paired else None,
                        "outer_error_nm": (float(tube.diameter_nm) - paired["true_outer_nm"]
                                           if paired else None),
                        "inner_error_nm": ((float(tube.inner_diameter_nm)
                                            if detector == "protocol"
                                            else float(tube.diameter_nm))
                                           - paired["true_inner_nm"] if paired else None),
                    }
                    if detector == "protocol":
                        row.update({
                            "straight": bool(tube.straight),
                            "suspended": bool(tube.suspended),
                            "fft_ok": bool(tube.fft_ok),
                            "fft_diameter_nm": float(tube.fft_diameter_nm),
                            "outer_minima_diameter_nm": float(tube.outer_minima_diameter_nm),
                            "background_ratio": float(tube.background_ratio),
                        })
                    else:
                        row.update({
                            "straight": None, "suspended": None, "fft_ok": None,
                            "fft_diameter_nm": None,
                            "outer_minima_diameter_nm": None,
                            "background_ratio": None,
                        })
                    records.append(row)
                    specimen_rows.append(row)
                    if paired:
                        frame_record["matched"][detector] += 1
            frames_meta.append(frame_record)
        # Per-specimen line.
        lm = [r for r in specimen_rows if r["detector"] == "legacy" and r["matched"]]
        pm = [r for r in specimen_rows if r["detector"] == "protocol" and r["matched"]]
        lstr = ("none" if not lm else
                f"outer {np.mean([r['outer_error_nm'] for r in lm]):+.2f}, "
                f"inner {np.mean([r['inner_error_nm'] for r in lm]):+.2f}")
        pstr = ("none" if not pm else
                f"outer {np.mean([r['outer_error_nm'] for r in pm]):+.2f}, "
                f"inner {np.mean([r['inner_error_nm'] for r in pm]):+.2f}")
        print(f"[{idx:2d}/{len(paths)}] {path.stem:>3} {int(optics.magnification)//1000:>3}k "
              f"frames {len(targets)} | legacy {len(lm)} matched ({lstr}) | "
              f"protocol {len(pm)} matched ({pstr})", flush=True)

    # Deduplicate truth segments per frame for a segment-level recall diagnostic.
    legacy_summary = summarize_detector(records, "legacy")
    protocol_summary = summarize_detector(records, "protocol")
    for name, summary in (("legacy", legacy_summary), ("protocol", protocol_summary)):
        total_truth = sum(f["n_truth_segments"] for f in frames_meta)
        matched_segments = set()
        for r in records:
            if r["detector"] == name and r["matched"]:
                matched_segments.add((r["sample"], r["frame"], r["truth_id"]))
        summary["truth_segments_in_frames"] = int(total_truth)
        summary["truth_segments_matched"] = int(len(matched_segments))
        summary["segment_recall"] = (round(len(matched_segments) / total_truth, 4)
                                     if total_truth else None)
    summary = {
        "description": "Offline detector validation on training specimens at Scherzer defocus; "
                       "both detectors run on identical camera frames.",
        "samples": [p.stem for p in paths], "frames_per_specimen": args.frames,
        "seed": args.seed, "pixels": args.pixels,
        "voltage_kv": float(args.voltage_kv), "cs_mm": cs_mm,
        "defocus_nm": float(scherzer_defocus_nm(cs_mm, voltage_v)),
        "n_specimens": len(paths), "n_frames": len(frames_meta),
        "total_detections": {"legacy": legacy_summary["detections"],
                             "protocol": protocol_summary["detections"]},
        "legacy": legacy_summary,
        "protocol": protocol_summary,
        "protocol_checks_matched": summarize_checks(records),
        "legacy_by_outer_diameter": by_diameter_bins(records, "legacy"),
        "protocol_by_outer_diameter": by_diameter_bins(records, "protocol"),
        "frames": frames_meta,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        columns = ["sample", "frame", "detector", "sample_frame", "pixel_nm", "magnification",
                   "defocus_nm", "measured_nm", "measured_inner_nm", "confidence",
                   "visible_length_nm", "angle_deg", "x_px", "y_px", "matched", "distance_nm",
                   "truth_id", "truth_strand", "truth_bundle", "truth_walls",
                   "true_outer_nm", "true_inner_nm", "outer_error_nm", "inner_error_nm",
                   "straight", "suspended", "fft_ok", "fft_diameter_nm",
                   "outer_minima_diameter_nm", "background_ratio"]
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

    print("\n=== Protocol vs legacy on the same frames ===")
    for label in ("legacy", "protocol"):
        s = summary[label]
        print(f"{label:8s}: det {s['detections']}, matched {s['matched']} "
              f"({s['match_rate']:.2f}), segment recall {s['segment_recall']}")
        for dim in ("outer", "inner"):
            d = s[dim]
            print(f"  vs true {dim:5s}: n={d['n']} bias={d['bias_nm']:+.3f} nm "
                  f"MAE={d['mae_nm']:.3f} nm RMSE={d['rmse_nm']:.3f} nm")
    checks = summary["protocol_checks_matched"]
    print("Protocol checks (matched):",
          {k: checks[k]["rate"] for k in ("straight", "fft_ok", "suspended", "all_three")},
          "mean confidence", checks["confidence"]["mean"])
    print(f"Wrote {args.out} and {args.csv if args.csv else '(no csv)'} "
          f"in {summary['wall_seconds']:.1f}s")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--samples", nargs="+")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--pixels", type=int, default=384)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--voltage-kv", type=float, default=80.0)
    parser.add_argument("--max-shift-nm", type=float, default=620.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
