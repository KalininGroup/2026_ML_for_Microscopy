"""Known-answer controls of the SHAPE study, built from the LMF runs only (no orbital-field run is read).

    python scripts/fields_selftest.py [--runs DIR] [--data DIR]

Pseudo-schemes are made from LMF at both temperatures by the same construction: a rigid energy shift, a reset-timing
warp, both, a 15 % admixture of the CT-QMC reference (a true shape gain of known size), its opposite (a shape loss),
a shifted admixture, a 3 meV broadening, and LMF itself. Writes results/fields_shape/selftest.json and exits 1 if a
registered control fails.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from fields_common import (DW, MAX_GAP, OUT, T_TEST, T_TRAIN, analyse, build, dump, interp_rows, parser,
                           profile_shift, qmc_padded, warp)

SHIFT_MEV, Q0, LAM, LAM_SMALL, BROAD = 3.0, (0.35, 0.80), 0.15, 0.06, 3.0
NO_GAIN = "NO SHAPE GAIN BEYOND DISPLACEMENT"


def shifted(src, name, mev):
    k = int(round(mev / DW))
    rows = np.roll(src.rows, k, axis=1)
    if k > 0:
        rows[:, :k] = src.rows[:, :1]
    elif k < 0:
        rows[:, k:] = src.rows[:, -1:]
    return src.derived(name, rows)


def timed(src, name, q):
    rows = interp_rows(src.nu, src.rows, warp(src.nu, q), MAX_GAP)
    bad = ~np.isfinite(rows).all(axis=1)
    rows[bad] = src.rows[bad]
    return src.derived(name, rows)


def mixed(src, name, Qrows, lam):
    g = src.grid
    lo = g.pad
    area = lambda r: np.trapezoid(r[:, lo:lo + g.n], dx=DW, axis=1)[:, None]
    ok = np.isfinite(Qrows).all(axis=1)
    rows = src.rows / area(src.rows)
    rows[ok] = np.clip((1 - lam) * rows[ok] + lam * Qrows[ok] / area(Qrows[ok]), 0.0, None)
    return src.derived(name, rows)


def main():
    a = parser(__doc__).parse_args()
    src, Qpad, targets = build(a.runs, a.data, ("LMF",))
    lmf = src["LMF"]
    Qsrc = {T: qmc_padded(a.data, T, lmf[T].nu, lmf[T].grid) for T in (T_TRAIN, T_TEST)}
    syn = {"LMF": lmf, "NULL": {}, "SHIFT": {}, "TIME": {}, "SHIFT+TIME": {}, "MIX": {}, "SHIFT+MIX": {}, "ANTIMIX": {},
           "BROAD": {}, "MIX06": {}}
    for T in (T_TRAIN, T_TEST):
        s = lmf[T]
        syn["NULL"][T] = s.derived("NULL", s.rows.copy())
        syn["SHIFT"][T] = shifted(s, "SHIFT", SHIFT_MEV)
        syn["TIME"][T] = timed(s, "TIME", Q0)
        syn["SHIFT+TIME"][T] = shifted(timed(s, "x", Q0), "SHIFT+TIME", SHIFT_MEV)
        syn["MIX"][T] = mixed(s, "MIX", Qsrc[T], LAM)
        syn["SHIFT+MIX"][T] = shifted(mixed(s, "x", Qsrc[T], LAM), "SHIFT+MIX", -SHIFT_MEV)
        syn["ANTIMIX"][T] = mixed(s, "ANTIMIX", Qsrc[T], -LAM)
        syn["MIX06"][T] = mixed(s, "MIX06", Qsrc[T], LAM_SMALL)
        syn["BROAD"][T] = s.derived("BROAD", gaussian_filter1d(s.rows, BROAD / DW, axis=1, mode="nearest"))
    res = analyse(syn, Qpad, targets)
    R, tt, tr = res["schemes"], str(T_TEST), str(T_TRAIN)
    mean = lambda S, T, k: R[S][T][k]["mean"]
    c0 = res["cost"]["c0"]["LMF"]
    checks = []

    def check(name, ok, detail):
        checks.append({"control": name, "pass": bool(ok), "detail": detail})

    keys = ("anch", "disp", "shape", "prof", "self", "cal")
    tab = lambda S: {T: {k: mean(S, T, k) for k in keys} for T in (tr, tt)}
    mB = {S: {T: res["maps"][S][f"B_{T}"] for T in (tr, tt)} for S in R}
    check("NULL: every benefit exactly zero", all(abs(mean("NULL", T, k)) < 1e-12 for T in (tr, tt) for k in keys),
          tab("NULL"))
    # displacement-only pseudo-schemes: the true shape benefit is zero
    g, k3, exact = lmf[T_TRAIN].grid, int(round(SHIFT_MEV / DW)), []
    for T in (T_TRAIN, T_TEST):
        Qw = g.window(Qpad[T])
        a0 = profile_shift(lmf[T].at(targets)[0], Qw, g)[0]
        a1 = profile_shift(syn["SHIFT"][T].at(targets)[0], Qw, g, offset=-k3)[0]
        exact.append(float(np.abs(a0 - a1).max()))
    check("SHIFT: translation profile exact when the shift range moves with the spectrum", max(exact) < 1e-12, exact)
    check("SHIFT: |profiled benefit| < 0.01 with the common +-10 meV range (range-limit effect)",
          all(abs(mean("SHIFT", T, "prof")) < 0.01 for T in (tr, tt)), {T: mean("SHIFT", T, "prof") for T in (tr, tt)})
    check("SHIFT: surrogate recovers +3 meV and identity timing; shape benefit exactly zero",
          all(mB["SHIFT"][T]["d0"] == SHIFT_MEV and mB["SHIFT"][T]["q"] == [0.25, 0.75]
              and abs(mean("SHIFT", T, "shape")) < 1e-12 for T in (tr, tt)),
          {T: [mB["SHIFT"][T]["d0"], mB["SHIFT"][T]["q"], mean("SHIFT", T, "shape")] for T in (tr, tt)})
    check("SHIFT: calibrated benefit exactly zero at the test temperature", abs(mean("SHIFT", tt, "cal")) < 1e-12,
          [mean("SHIFT", tt, "cal"), res["maps"]["SHIFT"]["A"], res["maps"]["LMF"]["A"]])
    check("SHIFT: self-centred benefit exactly zero", all(abs(mean("SHIFT", T, "self")) < 1e-12 for T in (tr, tt)),
          {T: mean("SHIFT", T, "self") for T in (tr, tt)})
    for S in ("TIME", "SHIFT+TIME"):
        check(f"{S}: surrogate recovers the planted timing; |shape benefit| < 1e-4",
              all(mB[S][T]["q"] == list(Q0) and abs(mean(S, T, "shape")) < 1e-4 for T in (tr, tt)),
              {T: [mB[S][T]["q"], mB[S][T]["d0"], mean(S, T, "shape")] for T in (tr, tt)})
        check(f"{S}: |calibrated benefit| < 0.02 at the test temperature (timing immunity is approximate)",
              abs(mean(S, tt, "cal")) < 0.02, [mean(S, tt, "cal"), res["maps"][S]["A"]])
    for S in ("SHIFT", "TIME", "SHIFT+TIME"):
        check(f"{S}: verdict {NO_GAIN}", R[S]["verdict"] == NO_GAIN, [R[S]["verdict"], tab(S)[tt]])
    # true shape changes
    check("MIX: anchored benefit equals 0.15 x LMF cost (1e-4)",
          all(abs(mean("MIX", T, "anch") - LAM * c0[T]) < 1e-4 for T in (tr, tt)),
          {T: [mean("MIX", T, "anch"), LAM * c0[T]] for T in (tr, tt)})
    check("MIX: displacement share exactly zero, shape benefit equals the anchored benefit",
          all(abs(mean("MIX", T, "disp")) < 1e-12 for T in (tr, tt)), tab("MIX"))
    for S in ("MIX", "SHIFT+MIX", "BROAD"):
        check(f"{S}: verdict SHAPE GAIN", R[S]["verdict"] == "SHAPE GAIN", [R[S]["verdict"], tab(S)[tt]])
    check("SHIFT+MIX: calibrated benefit equals that of MIX", abs(mean("SHIFT+MIX", tt, "cal") - mean("MIX", tt, "cal"))
          < 1e-12, [mean("SHIFT+MIX", tt, "cal"), mean("MIX", tt, "cal")])
    check("ANTIMIX: verdict SHAPE LOSS", R["ANTIMIX"]["verdict"] == "SHAPE LOSS", [R["ANTIMIX"]["verdict"],
                                                                                   tab("ANTIMIX")[tt]])
    properties = {
        "timing_only_spurious_benefit_test_T": {k: mean("TIME", tt, k) for k in ("cal", "prof", "self", "shape")},
        "broadening_split": tab("BROAD"),
        "broadening_fraction_kept_as_shape": {T: mean("BROAD", T, "shape") / mean("BROAD", T, "anch") for T in (tr, tt)},
        "small_admixture_0.06": {"verdict": R["MIX06"]["verdict"], **tab("MIX06")[tt]}}
    n_fail = sum(not c["pass"] for c in checks)
    dump({"planted": {"shift_meV": SHIFT_MEV, "timing": Q0, "admixture": LAM, "broadening_meV": BROAD},
          "n_rows": len(targets), "targets": targets.tolist(), "checks": checks, "n_fail": n_fail,
          "lmf_cost": c0, "maps": res["maps"], "properties": properties,
          "table": {S: {T: {k: mean(S, T, k) for k in R[S][T]} for T in (tr, tt)} | {"verdict": R[S]["verdict"]}
                    for S in R}}, OUT / "selftest.json")
    for c in checks:
        print("PASS" if c["pass"] else "FAIL", c["control"])
    print(f"{len(checks) - n_fail}/{len(checks)} passed; rows {len(targets)}")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
