"""Scoring formulas of SPEC_challenge_3_10.md section 4. Lengths are in nm.

Conventions fixed here where the specification leaves room (each is listed
in NOTE_evaluation_harness.md for the PI to confirm):

* The predicted onset is the first line with p_deg >= tau, or -1.
* The predicted class is 0 when no line triggered; otherwise it is the most
  probable of classes 1-4 on the last line of the scan.
* tau is the smallest threshold whose false-alarm rate on clean scans is at
  most the target.
* The surface offset removed before the RMSE is the mean difference over the
  scored (post-onset) lines.
"""

import numpy as np

N_CLASSES = 5
RADIUS_CLASSES = (1, 2)  # D-010: gradual blunting and abrupt fracture only


def predicted_onset(p_deg, tau):
    """First line with p_deg >= tau, or -1 if there is none."""
    hits = np.flatnonzero(np.asarray(p_deg, dtype=np.float64) >= tau)
    return int(hits[0]) if hits.size else -1


def latency(onset_predicted, onset_true, n_lines):
    """Return (lines, outcome) for one degraded scan.

    outcome is "valid" (trigger at or after the true onset), "premature"
    (before it) or "missed" (none). Premature and missed cost n_lines - onset.
    """
    if onset_true < 0:
        raise ValueError("latency is defined for degraded scans only")
    if onset_predicted < 0:
        return n_lines - onset_true, "missed"
    if onset_predicted < onset_true:
        return n_lines - onset_true, "premature"
    return onset_predicted - onset_true, "valid"


def false_alarm_rate(peak_by_clean_scan, tau):
    """Fraction of clean scans whose highest p_deg reaches tau."""
    peaks = np.asarray(peak_by_clean_scan, dtype=np.float64)
    if peaks.size == 0:
        raise ValueError("the false-alarm rate needs at least one clean scan")
    return float(np.mean(peaks >= tau))


def calibrate_threshold(peak_by_clean_scan, target_far=0.05):
    """Smallest tau with false_alarm_rate <= target_far on the given scans.

    With n clean scans, floor(target_far * n) of them may trigger. tau is the
    next float above the highest peak that must stay silent; a tau above 1
    means no threshold on a probability meets the target.
    """
    peaks = np.sort(np.asarray(peak_by_clean_scan, dtype=np.float64))[::-1]
    if peaks.size == 0:
        raise ValueError("calibration needs at least one clean scan")
    allowed = int(np.floor(target_far * peaks.size + 1e-12))
    return float(np.nextafter(peaks[allowed], np.inf))


def predicted_class(onset_predicted, final_class_probs):
    """0 without a trigger, else the most probable damaged class at the end."""
    if onset_predicted < 0:
        return 0
    return 1 + int(np.argmax(np.asarray(final_class_probs, dtype=np.float64)[1:]))


def confusion_matrix(true_classes, predicted_classes, n_classes=N_CLASSES):
    """counts[t, p] = scans of true class t predicted as p."""
    counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(true_classes, predicted_classes):
        counts[int(t), int(p)] += 1
    return counts


def f1_per_class(counts):
    """F1 of every class from a confusion matrix; 0 where it is undefined."""
    counts = np.asarray(counts, dtype=np.float64)
    hit = np.diag(counts)
    denominator = counts.sum(axis=0) + counts.sum(axis=1)
    return np.divide(2 * hit, denominator, out=np.zeros_like(hit), where=denominator > 0)


def macro_f1(true_classes, predicted_classes, n_classes=N_CLASSES):
    """Unweighted mean F1 over all n_classes, absent classes included."""
    return float(f1_per_class(confusion_matrix(true_classes, predicted_classes, n_classes)).mean())


def radius_rmse(radius_predicted, radius_true, onset_true):
    """RMSE of the effective radius over lines onset_true .. end."""
    predicted = np.asarray(radius_predicted, dtype=np.float64)
    truth = np.asarray(radius_true, dtype=np.float64)
    if predicted.shape != truth.shape or truth.ndim != 1:
        raise ValueError("radius arrays must be one value per line")
    if not 0 <= onset_true < truth.size:
        raise ValueError("radius RMSE needs an onset inside the scan")
    return float(np.sqrt(np.mean((predicted[onset_true:] - truth[onset_true:]) ** 2)))


def surface_rmse(surface_predicted, surface_true, onset_true):
    """Height RMSE over lines onset_true .. end after removing one constant."""
    predicted = np.asarray(surface_predicted, dtype=np.float64)
    truth = np.asarray(surface_true, dtype=np.float64)
    if predicted.shape != truth.shape or truth.ndim != 2:
        raise ValueError("surface arrays must share one 2D shape")
    if not 0 <= onset_true < truth.shape[0]:
        raise ValueError("surface RMSE needs an onset inside the scan")
    difference = predicted[onset_true:] - truth[onset_true:]
    return float(np.sqrt(np.mean((difference - difference.mean()) ** 2)))


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"n": 0, "mean": None, "median": None}
    return {"n": int(values.size), "mean": float(values.mean()),
            "median": float(np.median(values))}


def score_scans(scans, tau, target_far=0.05):
    """Aggregate every metric over a list of per-scan records.

    Each record holds scan_id, degradation_class, onset_line, n_lines, p_deg
    (one value per line) and final_class_probs, plus optionally radius_rmse
    and surface_rmse already computed against the truth of that scan.
    """
    clean_peaks, true_classes, predicted_classes, rows = [], [], [], []
    latencies = {c: [] for c in range(1, N_CLASSES)}
    outcomes = {"valid": 0, "premature": 0, "missed": 0}
    valid_delays = []
    for scan in scans:
        truth, onset = int(scan["degradation_class"]), int(scan["onset_line"])
        if (truth == 0) != (onset < 0):
            raise ValueError(f"{scan['scan_id']}: class and onset line disagree")
        trigger = predicted_onset(scan["p_deg"], tau)
        guess = predicted_class(trigger, scan["final_class_probs"])
        true_classes.append(truth)
        predicted_classes.append(guess)
        row = {"scan_id": scan["scan_id"], "degradation_class": truth,
               "onset_line": onset, "predicted_onset": trigger, "predicted_class": guess}
        if truth == 0:
            clean_peaks.append(float(np.max(scan["p_deg"])))
        else:
            lines, outcome = latency(trigger, onset, int(scan["n_lines"]))
            latencies[truth].append(lines)
            outcomes[outcome] += 1
            if outcome == "valid":
                valid_delays.append(lines)
            row.update(latency_lines=int(lines), outcome=outcome)
        for key in ("radius_rmse", "surface_rmse"):
            if scan.get(key) is not None:
                row[key] = float(scan[key])
        rows.append(row)
    counts = confusion_matrix(true_classes, predicted_classes)
    far = false_alarm_rate(clean_peaks, tau)
    everything = [v for c in latencies for v in latencies[c]]
    radius = [r["radius_rmse"] for r in rows
              if r["degradation_class"] in RADIUS_CLASSES and "radius_rmse" in r]
    surface = [r["surface_rmse"] for r in rows
               if r["degradation_class"] > 0 and "surface_rmse" in r]
    return {
        "n_scans": len(rows),
        "tau": float(tau),
        "false_alarm_rate_clean": far,
        "meets_far_target": bool(far <= target_far + 1e-12),
        "target_far": float(target_far),
        "latency_lines": _summary(everything),
        "latency_lines_by_class": {str(c): _summary(v) for c, v in latencies.items()},
        "latency_lines_valid_triggers_only": _summary(valid_delays),
        "trigger_outcomes_degraded": outcomes,
        "macro_f1": float(f1_per_class(counts).mean()),
        "f1_by_class": [float(v) for v in f1_per_class(counts)],
        "confusion_true_by_predicted": counts.tolist(),
        "radius_rmse_nm_classes_1_2": _summary(radius),
        "surface_rmse_nm_degraded": _summary(surface),
        "per_scan": rows,
    }
