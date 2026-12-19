"""Synthetic case (b): does the sequential test save EDS time against fixed time,
on the same block and with the same error?

Synthetic: blocks of 3 x 3 pixels; Poisson Cu Kα + Zn Kα counts at the rate measured on
brass (744 per pixel in 0.5 s); Zn fractions of the phases 0.3223 and 0.3819; pure blocks
(37% Zn-rich) and, separately, mixed blocks (from 2 to 7 of the 9 Zn-rich pixels). Fine
steps: 1/64 of the full time per pixel.
Stopping: Wald test with 5% error for each phase (cumulative likelihood ratio outside
1/19 to 19, without a prior), or the full time. The first version stopped by the posterior
probability with the 37% prior: the error was 4.4% on Zn-rich blocks and 1.3% on Cu-rich
blocks, not the equal 5% first planned.
Phase fractions: known, or learned in a pilot of 10 blocks at full time (EM of two
binomials).
Real: the brass cube split binomially into halves A and B; A provides 32 nested levels
down to 0.25 s per pixel, B the reference (only the blocks where it decides).

Criterion, written before running (20 seeds): the fixed comparison time is the shortest
with error less than or equal to the sequential's. The sequential test stays in the program
if it spends at most 70% of that fixed time (Wald predicts about 50%); if the saving is
less than 10%, the program switches to fixed time with block aggregation. For mixed
blocks, the report shows the fraction that reaches the full time without deciding and
the share of time they consume.

usage: python case_eds_dwell.py <folder Brass/data/Brass>
"""

import io
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

F_CU, F_ZN, PI_ZN = 0.3223, 0.3819, 0.37
RATE, T_PX, STEPS = 744 / 0.5, 0.5, 64
LIM = np.log(0.95 / 0.05)


def log_weights(f_cu, f_zn):
    """Log-weights for the Wald test: log(Zn/Cu) and log((1-Zn)/(1-Cu))."""
    return np.log(f_zn / f_cu), np.log((1 - f_zn) / (1 - f_cu))


def sequential(zn, cu, lz, lc):
    """Sequential Wald test. zn, cu: counts per step (blocks, steps).
    Returns steps used, decision (+1 Zn) and whether decided."""
    L = np.cumsum(zn * lz + cu * lc, axis=1)
    exits = np.abs(L) >= LIM
    k = np.where(exits.any(1), exits.argmax(1), L.shape[1] - 1)
    return k + 1, np.sign(L[np.arange(len(L)), k]), exits.any(1)


def matched_fixed(zn, cu, lz, lc, truth, target_error):
    """Smallest number of fixed steps with error ≤ target_error (against the given truth)."""
    L = np.cumsum(zn * lz + cu * lc, axis=1)
    errors = np.mean(np.sign(L) != truth[:, None], axis=0)
    ok = np.nonzero(errors <= target_error)[0]
    return (ok[0] + 1 if len(ok) else np.nan), errors


def binomial_em(zn, n, it=300):
    """Fit a two-component binomial mixture by EM, returning sorted phase fractions."""
    p = np.percentile(zn / n, [25, 75]).astype(float)
    w = 0.5
    for _ in range(it):
        l1 = zn * np.log(p[1]) + (n - zn) * np.log(1 - p[1]) + np.log(w)
        l0 = zn * np.log(p[0]) + (n - zn) * np.log(1 - p[0]) + np.log(1 - w)
        r = expit(l1 - l0)
        w = float(np.clip(r.mean(), 1e-3, 1 - 1e-3))
        p = np.array([((1 - r) * zn).sum() / ((1 - r) * n).sum(), (r * zn).sum() / (r * n).sum()])
    return np.sort(p)


def synthetic_blocks(rng, n_zn):
    """Generate Poisson Cu and Zn counts for synthetic blocks.
    n_zn: number of Zn-rich pixels per block (0–9)."""
    F = (n_zn * F_ZN + (9 - n_zn) * F_CU) / 9
    n = rng.poisson(9 * RATE * T_PX / STEPS, (len(n_zn), STEPS))
    zn = rng.binomial(n, F[:, None])
    return zn, n - zn


def q3(x, fmt="{:.3f}"):
    """Return median [10%; 90%] of x as a formatted string."""
    q = np.nanpercentile(x, [10, 50, 90])
    return f"{fmt.format(q[1])} [{fmt.format(q[0])}; {fmt.format(q[2])}]"


if __name__ == "__main__":
    print("values: median [10%; 90%] over 20 seeds; times in s per pixel")
    for label in ("known fractions", "fractions learned in the pilot"):
        ratio, t_seq, t_fix, err, mix_ind, partial_mix, ez, ec = [], [], [], [], [], [], [], []
        for s in range(20):
            rng = np.random.default_rng(s)
            n_zn = np.where(rng.random(2000) < PI_ZN, 9, 0)
            truth = np.where(n_zn == 9, 1.0, -1.0)
            zn, cu = synthetic_blocks(rng, n_zn)
            if label.startswith("known fractions"):
                lz, lc = log_weights(F_CU, F_ZN)
            else:
                px_zn = rng.random(90) < PI_ZN
                n_p = rng.poisson(RATE * T_PX, 90)
                z_p = rng.binomial(n_p, np.where(px_zn, F_ZN, F_CU))
                f_cu, f_zn = binomial_em(z_p, n_p)
                lz, lc = log_weights(f_cu, f_zn)
            k, dec, decided = sequential(zn, cu, lz, lc)
            e = np.mean(dec != truth)
            ez.append(np.mean(dec[truth > 0] != 1))
            ec.append(np.mean(dec[truth < 0] != -1))
            kf, _ = matched_fixed(zn, cu, lz, lc, truth, e)
            ts, tf = k.mean() * T_PX / STEPS, kf * T_PX / STEPS
            ratio.append(ts / tf)
            t_seq.append(ts)
            t_fix.append(tf)
            err.append(e)
            nm = rng.integers(2, 8, 500)
            zm, cm = synthetic_blocks(rng, nm)
            km, _, dm = sequential(zm, cm, lz, lc)
            mix_ind.append(1 - dm.mean())
            partial_mix.append(km.sum() / (km.sum() + 4 * k.sum() * 500 / 2000))  # 20% mixed in a field of 2500 blocks
        print(
            f"\n[synthetic, {label}] pure 3 × 3 blocks: sequential {q3(t_seq, '{:.4f}')} s with error "
            f"{q3(err, '{:.3%}')} (Zn-rich blocks {q3(ez, '{:.2%}')}; Cu-rich blocks {q3(ec, '{:.2%}')}); "
            f"fixed time with the same error {q3(t_fix, '{:.4f}')} s; ratio {q3(ratio, '{:.2f}')}"
        )
        print(
            f"  mixed blocks: {q3(mix_ind, '{:.0%}')} reach full time without deciding; "
            f"they take {q3(partial_mix, '{:.0%}')} of the EDS time (with 20% mixed blocks)"
        )
        r = np.median(ratio)
        print(
            "  verdict: "
            + (
                "sequential stays"
                if r <= 0.7
                else "switch to fixed time with aggregation"
                if r >= 0.9
                else "intermediate zone: decide in the replay"
            )
        )

    # ---------------------------------------------------------------- real: brass cube, independent halves
    E = Path(sys.argv[1]) / "EDS"
    cube = np.load(E / "eds_spectral_cube_counts.npy")
    en = np.load(E / "eds_spectral_energy_eV.npy") / 1000.0

    def window(e0, w=0.10):
        return np.round(cube[..., (en > e0 - w) & (en < e0 + w)].sum(-1)).astype(np.int64)

    CU, ZN = window(8.048), window(8.638)
    N_LEVELS = 32

    def block(x):
        return x[:90, :90].reshape(30, 3, 30, 3).sum((1, 3)).ravel()

    for label in ("known fractions (optimistic)", "fractions learned in the pilot"):
        ratio, t_seq, t_fix, err, undecided, ez, ec = [], [], [], [], [], [], []
        for s in range(20):
            rng = np.random.default_rng(100 + s)
            cu_a, zn_a = rng.binomial(CU, 0.5), rng.binomial(ZN, 0.5)
            cu_b, zn_b = CU - cu_a, ZN - zn_a
            nc, nz = [cu_a], [zn_a]
            for k in range(N_LEVELS - 1, 0, -1):  # nested thinning: level k keeps k/(k+1) of level k+1
                nc.append(rng.binomial(nc[-1], k / (k + 1)))
                nz.append(rng.binomial(nz[-1], k / (k + 1)))
            nc, nz = nc[::-1], nz[::-1]
            if label.startswith("known fractions"):
                lz, lc = log_weights(F_CU, F_ZN)
            else:
                pilot = rng.choice(900, 10, replace=False)
                m = np.zeros((30, 30), bool).ravel()
                m[pilot] = True
                m = np.repeat(np.repeat(m.reshape(30, 30), 3, 0), 3, 1)
                f_cu, f_zn = binomial_em(zn_a[m], (zn_a + cu_a)[m])
                lz, lc = log_weights(f_cu, f_zn)
            # counts per step: difference between consecutive levels (disjoint by construction)
            zn_s = np.diff(np.stack([np.zeros(900)] + [block(x) for x in nz], 1), axis=1)
            cu_s = np.diff(np.stack([np.zeros(900)] + [block(x) for x in nc], 1), axis=1)
            Lb = block(zn_b) * np.log(F_ZN / F_CU) + block(cu_b) * np.log((1 - F_ZN) / (1 - F_CU))
            ref = np.abs(Lb) >= LIM
            k, dec, decided = sequential(zn_s, cu_s, lz, lc)
            e = np.mean(dec[ref] != np.sign(Lb[ref]))
            ez.append(np.mean(dec[ref & (Lb > 0)] != 1))
            ec.append(np.mean(dec[ref & (Lb < 0)] != -1))
            kf, _ = matched_fixed(zn_s[ref], cu_s[ref], lz, lc, np.sign(Lb[ref]), e)
            ts, tf = k.mean() * 0.25 / N_LEVELS, kf * 0.25 / N_LEVELS
            ratio.append(ts / tf)
            t_seq.append(ts)
            t_fix.append(tf)
            err.append(e)
            undecided.append(1 - decided.mean())
        print(
            f"\n[real, brass, {label}] 3 × 3 blocks, down to 0.25 s per pixel: sequential "
            f"{q3(t_seq, '{:.4f}')} s with error {q3(err, '{:.2%}')} against half B "
            f"(Zn-rich blocks {q3(ez, '{:.2%}')}; Cu-rich blocks {q3(ec, '{:.2%}')}); "
            f"fixed time with the same error {q3(t_fix, '{:.4f}')} s; ratio {q3(ratio, '{:.2f}')}; "
            f"undecided {q3(undecided, '{:.1%}')}"
        )
        print(
            f"  total EDS time on the field (900 blocks): sequential {np.median(t_seq) * 8100:.0f} s, "
            f"matched fixed {np.median(t_fix) * 8100:.0f} s, full acquisition 4050 s"
        )
