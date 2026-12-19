"""Two-pass evaluation of user-supplied simulation scenes. No target enters a policy."""
import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import inputs, scalar


def ratio(x, y):
    return float(x / y) if y else None


def upper(k, n):
    if not n:
        return None
    return 1.0 if k == n else float(beta.ppf(.95, k + 1, n - k))


def summary(rows):
    issued = [r for r in rows if r["decision"] == "report"]
    m = len(issued)
    n = len(rows)
    wrong = sum(r["wrong"] for r in issued)
    vulnerable = sum(r["vulnerable"] for r in issued)
    coverage = sum(r["band_covers"] for r in issued)
    frames = sum(r["total_frames"] for r in rows)
    assert n and frames == sum(r["object_frames"] + r["reference_frames"] for r in rows)

    def mean(group, key):
        return ratio(sum(r[key] for r in group), len(group))

    return dict(method=rows[0]["method"], attempts=n, issued=m, refused=n-m, issue_rate=m/n,
                object_frames=frames//2, reference_frames=frames//2, frames=frames,
                object_counts_per_pixel=sum(r["object_counts_per_pixel"] for r in rows),
                reference_counts_per_pixel=sum(r["reference_counts_per_pixel"] for r in rows),
                frames_per_attempt=frames/n, frames_per_issue=ratio(frames, m),
                frames_per_correct=ratio(frames, m-wrong),
                wrong=wrong, wrong_per_attempt=wrong/n, wrong_per_issue=ratio(wrong, m),
                wrong_upper95=upper(wrong, m),
                vulnerable=vulnerable, vulnerable_per_issue=ratio(vulnerable, m),
                vulnerable_per_attempt=vulnerable/n, vulnerable_upper95=upper(vulnerable, m),
                covered=coverage, coverage_per_issue=ratio(coverage, m), coverage_per_attempt=coverage/n,
                band_type=rows[0]["band_type"], width_rad=mean(issued, "width_rad"),
                scalar_mae_rad=mean(issued, "abs_error_rad"),
                phase_rmse_all=mean(rows, "phase_rmse_rad"),
                phase_rmse_issued=mean(issued, "phase_rmse_rad"),
                gradient_rmse_all=mean(rows, "gradient_rmse_rad_per_pixel"),
                gradient_rmse_issued=mean(issued, "gradient_rmse_rad_per_pixel"))


def score(index, methods=scalar.METHODS):
    """Hold predicted maps in private temporary storage before opening any target."""
    cases = inputs.scenes(index)
    sealed = []
    seen = set()
    groups = {k: [] for k in methods}
    with tempfile.TemporaryDirectory(prefix="phase-simulation-") as tmp:
        for i, (name, path, target) in enumerate(cases):
            x = inputs.stack(inputs.counts(path))
            signature = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).digest()
            if signature in seen:
                raise ValueError("Repeated count history under a different name.")
            seen.add(signature)
            results = scalar.compare(x, methods)
            records = {}
            # Shared maps are saved once per scene. A digest prevents a mismatch on reload.
            for key, value in results.items():
                image = np.ascontiguousarray(value.image, dtype="<f8")
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                dest = Path(tmp) / f"{i}-{digest}.npy"
                if not dest.exists():
                    with dest.open("xb") as f:
                        np.save(f, image, allow_pickle=False)
                records[key] = (replace(value, image=None), dest, digest)
            sealed.append((name, target, records))
        for _, target, records in sealed:
            y = inputs.target(target)
            for key, (value, dest, digest) in records.items():
                image = np.load(dest, allow_pickle=False)
                if hashlib.sha256(image.tobytes()).hexdigest() != digest:
                    raise ValueError("Prediction changed before grading.")
                row = scalar.evaluate(replace(value, image=image), y)
                groups[key].append(row)
    return dict(simulation_only=True, attempts=len(cases),
                evaluation="All policies stopped before any target phase was read.",
                uncertainty="Per-method one-sided upper bounds require independent comparable parents.",
                methods=[summary(rows) for rows in groups.values()])
