"""Is the failure a covariate shift?  Signed errors per ROI + an image-only OOD score (distance of the ROI's summary statistics to the
nearest TRAINING ROI, z-scored with training stats; definition fixed in advance, no tuning)."""
import numpy as np, json, sys
sys.path.insert(0, "c3p19")
import seg, policy
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from reliable_sem.core import Dataset, normalize

D = policy.D; P = policy.P
def summ(roi):
    v = []
    for view in ("bse_low", "se_low"):
        a = D.image(roi, view).astype(float); n = normalize(a); g = np.hypot(*np.gradient(gaussian_filter(n, 1)))
        v += [a.mean() / 255, a.std() / 255, np.median(g), np.percentile(n, 25), np.percentile(n, 75)]
    return np.array(v)
S = {r: summ(r) for r in policy.ROIS}
rows = []
for held in policy.SPECS:
    tr = [r for r in policy.ROIS if policy.SPEC[r] != held]; X = np.array([S[r] for r in tr]); mu, sd = X.mean(0), X.std(0) + 1e-6
    for r in policy.ROIS:
        if policy.SPEC[r] != held: continue
        z = (S[r] - mu) / sd; d = min(np.linalg.norm(z - (S[t] - mu) / sd) for t in tr)
        p = policy.est("low2/both", r, P["outer"]); rows.append((held, r, d, p - policy.TRUTH[r], policy.disagree(r, P["outer"])))
print("%-34s %6s %8s %8s" % ("roi", "OOD", "signed pp", "disagree"))
for h, r, d, e, dg in rows: print("%-34s %6.2f %8.1f %8.3f" % (r, d, e * 100, dg))
ood = [x[2] for x in rows]; ae = [abs(x[3]) for x in rows]
print("Spearman(OOD, |err|) = %.2f   Spearman(disagree, |err|) = %.2f" % (spearmanr(ood, ae)[0], spearmanr([x[4] for x in rows], ae)[0]))
print("mean signed error per specimen (pp):", {h: round(np.mean([x[3] for x in rows if x[0] == h]) * 100, 1) for h in policy.SPECS})
# abstention by OOD within pooled ROIs (coverage vs conditional MAE), vs random
order = np.argsort(ood)
for cov in (1.0, .75, .5, .25):
    k = max(1, int(round(cov * len(rows)))); sel = order[:k]
    print(f"coverage {cov:4.2f}: OOD-gate MAE {np.mean(np.array(ae)[sel]) * 100:6.2f}  (accept-all {np.mean(ae) * 100:.2f})")
