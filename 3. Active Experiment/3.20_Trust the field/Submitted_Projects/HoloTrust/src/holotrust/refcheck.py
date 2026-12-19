"""Reference verification: is the reference itself trustworthy?

Repeating the same acquisition cannot reveal a reference that is wrong in the
same way every time. An *independent* reference can. Reconstructing one
reference hologram against another gives a reference-vs-reference phase whose
measurement should be zero if the two share the same instrumental phase; the
object drops out exactly (phi_obj - phi_A) - (phi_obj - phi_B) = phi_B - phi_A.

Rule (declared before evaluation, not tuned): pair the first k original
references with k fresh references, take the mean reference-vs-reference
measurement, and flag ``reference_inconsistent`` when |mean| > 3 sigma, with
sigma = max(noise budget, observed scatter) / sqrt(k). The k fresh frames are
charged. A flag says the two references disagree; it cannot say which one is
right, so the recommended action is to verify against a known field-free
region or acquire a third reference.
"""

from __future__ import annotations

import numpy as np

from .decide import analyse_pair

Z_FLAG = 3.0


def reference_check(original_refs, fresh_refs, *, carrier=(0, 28), radius=8, seed=0):
    k = min(len(original_refs), len(fresh_refs))
    recs = [analyse_pair(fresh_refs[i], original_refs[i], carrier=carrier, radius=radius, seed=seed + i) for i in range(k)]
    if any(r.error or not np.isfinite(r.sigma) for r in recs) or k < 2:
        return {"status": "unavailable", "flag": False, "extra_frames": k}
    v = np.array([r.value for r in recs])
    s_budget = float(np.sqrt(np.mean([r.sigma**2 for r in recs])))
    s = max(s_budget, float(np.std(v, ddof=1)))
    mean = float(v.mean())
    z = mean / (s / np.sqrt(k))
    return {
        "status": "checked",
        "ref_vs_ref_rad": mean,
        "sigma_rad": s / np.sqrt(k),
        "z": float(z),
        "flag": bool(abs(z) > Z_FLAG),
        "extra_frames": k,
    }
