"""The recorded errors again with other camera scales. python corrected_scale.py (after check.py ... real)

21.5 pixels per degree is our scale, 23 the one that fits the stage along alpha. 23 was chosen on this same alpha series,
so the smaller error along alpha is no independent test; the beta series did not choose it."""
import numpy as np
import tilt as T

P = T.pole.copy()
for scale in (21.5, 23.0):
    T.pole = P * 21.5 / scale; A, B, t = T.A, T.B, T.tilt; e = []
    for i in A:
        m = A[A != i]; u = T.direction(m)[0]; e.append(abs(t[i, 0] + T.correction(i, u)[0] - np.mean([t[j, 0] + T.correction(j, u)[0] for j in m])))
    e, s = np.array(e), T.s[A] * 21.5 / scale; u, g = T.direction(A); axis = np.mean([t[j] + T.correction(j, u) for j in A], 0)
    d = np.abs([t[i] + T.correction(i, u) - axis for i in B])[:, 1]; k = B[t[B, 1] <= .45]; f = np.polyfit(t[k, 1], [T.correction(i, u)[1] for i in k], 1)[0]
    print("%.1f px/deg: pole moves %.2f deg per stage degree along alpha | alpha error median %.2f worst %.2f, within 2 stated %d of %d | beta median %.2f worst %.2f, lower half %.2f deg per stage degree" % (scale, g, np.median(e), e.max(), (e < 2 * s).sum(), len(A), np.median(d), d.max(), -f))
