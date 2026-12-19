"""From the pole to the two stage corrections, with uncertainty, against the recorded angles. python tilt.py (after check.py ... real)

The camera scale comes from the crystal. The only thing taken from the stage is the direction in which alpha moves the pole, and the sign of beta;
the beta axis is at right angles to alpha by the construction of a double-tilt holder."""
import json
import numpy as np

R0 = json.load(open("results/recorded.json")); pole, ok, s = [np.array([r[k] for r in R0]) for k in ("pole", "accepted", "uncertainty")]; tilt = np.array([r["tilt"] or (np.nan, np.nan) for r in R0]); name = np.array([r["frame"] for r in R0])
A = np.nonzero(ok & (np.abs(tilt[:, 1] - .24) < .005))[0]; B = np.nonzero(ok & (np.abs(tilt[:, 0] + .80) < .005))[0]


def direction(k):
    """Unit vector on the camera along which the pole moves when alpha grows (line through the alpha series)."""
    t = tilt[k, 0] - tilt[k, 0].mean(); v = t @ (pole[k] - pole[k].mean(0)) / (t @ t); return v / np.hypot(*v), np.hypot(*v)


def correction(k, u):
    """Change of (alpha, beta) that brings the pole on the beam, degrees."""
    ub = np.array([u[1], -u[0]]); return -pole[k] @ u, -pole[k] @ ub                    # the pole moves to the left of the camera when beta grows (beta series, lower half)


if __name__ == "__main__":
    u, g = direction(A); print("alpha moves the pole towards %.1f deg on the camera, %.2f deg per stage degree (scale 21.5 px/deg)" % (np.degrees(np.arctan2(u[1], u[0])), g))
    print("ALPHA SERIES. Each pattern says where the zone axis is (recorded angle + correction): all should say the same."); rows = []
    for i in A:
        m = A[A != i]; um, gm = direction(m); da, db = correction(i, um); ref = np.array([np.add(tilt[j], correction(j, um)) for j in m]); loo = np.polyfit([pole[j] @ um for j in m], tilt[m, 0], 1) @ [pole[i] @ um, 1]
        rows.append((tilt[i, 0], da, db, s[i], tilt[i, 0] + da - ref[:, 0].mean(), .24 + db - ref[:, 1].mean(), loo - tilt[i, 0]))
    R = np.array(rows); R = R[np.argsort(R[:, 0])]
    for r in R: print("  alpha %5.2f  correction alpha %+.2f, beta %+.2f, each +- %.2f | disagreement with the other patterns: alpha %+.2f, beta %+.2f | alpha error with the stage calibrated on the others %+.2f" % tuple(r))
    for n, c in (("alpha, crystal scale only", 4), ("beta (kept still in this series)", 5), ("alpha, stage calibrated on the others", 6)): e = np.abs(R[:, c]); print("  %-40s median %.2f worst %.2f | within 1 and 2 stated: %.0f %%, %.0f %% (honest 68, 95)" % (n, np.median(e), e.max(), 100 * np.mean(e < R[:, 3]), 100 * np.mean(e < 2 * R[:, 3])))
    x, y = tilt[A, 0] - tilt[A, 0].mean(), pole[A] @ u; r = y - y.mean() - g * x; se = np.sqrt(r @ r / (len(A) - 2) / (x @ x)); w = np.sqrt(s[A] ** 2 + (.08 ** 2 - .03 ** 2) * (pole[A] ** 2).sum(1)); e = np.abs([tilt[i, 0] + correction(i, direction(A[A != i])[0])[0] - np.mean([tilt[j, 0] + correction(j, direction(A[A != i])[0])[0] for j in A[A != i]]) for i in A])
    print("  scale against stage: %.3f +- %.3f deg per stage degree (1 standard error of the line, %d patterns). With 8 %% instead of 3 %% for the scale: alpha error within 1 and 2 stated: %d and %d of %d, stated median %.2f" % (g, se, len(A), (e < w).sum(), (e < 2 * w).sum(), len(A), np.median(w)))
    print("  without any pattern (always answer the mean of the series): median %.2f worst %.2f" % (np.median(np.abs(R[:, 0] - R[:, 0].mean())), np.abs(R[:, 0] - R[:, 0].mean()).max()))
    print("BETA SERIES"); za = np.array([np.add(tilt[j], correction(j, u)) for j in A]).mean(0); print("  zone axis from the alpha series: alpha %.2f beta %.2f" % tuple(za)); D = []
    for i in B[np.argsort(tilt[B, 1])]: da, db = correction(i, u); D.append((tilt[i, 1], tilt[i, 0] + da - za[0], tilt[i, 1] + db - za[1])); print("  %s beta %5.2f  correction alpha %+.2f, beta %+.2f, each +- %.2f | disagreement with the alpha series: alpha %+.2f, beta %+.2f" % (name[i], tilt[i, 1], da, db, s[i], D[-1][1], D[-1][2]))
    D = np.array(D); print("  median disagreement alpha %.2f, beta %.2f; worst %.2f, %.2f" % (*np.median(np.abs(D[:, 1:]), 0), *np.abs(D[:, 1:]).max(0))); k = B[tilt[B, 1] <= .45]; f = np.polyfit(tilt[k, 1], [correction(i, u)[1] for i in k], 1); print("  lower half (beta <= 0.44, n %d): correction changes by %.2f deg per stage degree, should be -1" % (len(k), f[0]))
    dup = [(i, j) for a, i in enumerate(B) for j in B[a + 1:] if np.allclose(tilt[i], tilt[j])]; print("REPEATS at the same recorded tilt:", [(str(name[i]), str(name[j]), round(float(np.hypot(*(pole[i] - pole[j]))), 3)) for i, j in dup])
