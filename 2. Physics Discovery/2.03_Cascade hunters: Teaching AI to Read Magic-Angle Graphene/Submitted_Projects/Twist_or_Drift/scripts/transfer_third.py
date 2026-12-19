"""Secondary third-temperature check of the transfer study (protocol Section 14, A9). Descriptive; no criterion.

The corrections learned on all usable non-integer rows at 11.6 K, and separately at 46.4 K (confirm.json), are applied
unchanged to the IPT spectra at 6 K and 23.2 K at nu = 0, 1.5 and 2 and compared with the CT-QMC temperature tables
(temperature_plot_1/2/3: nu = -2, -1.5, 0), mirrored in energy to positive filling and interpolated linearly in
temperature between the two bracketing tabulated temperatures. No extrapolation: a temperature outside a table is
not evaluated. The sign convention and the interpolation are checked first.

    python scripts/transfer_third.py            # -> results/transfer_model/third_temperature.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transfer_common as tc

TABLES = {2.0: ("temperature_plot_1", "aw_10.0.dat"), 1.5: ("temperature_plot_2", "aw_10.5.dat"), 0.0: ("temperature_plot_3", "aw_12.0.dat")}
stamp = json.loads((tc.OUT / "prereg_stamp.json").read_text())
assert stamp["prereg_sha256"] == tc.sha256(tc.OUT / "PREREG_TRANSFER.md"), "protocol changed after the stamp"
conf = json.loads((tc.OUT / "confirm.json").read_text())
fits = {float(d["learn_T"]): {m: d["fitted"][m]["x"] for m in ("C0", "C1", "C2", "C3")} for d in conf["deploy"]}
r4 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 4)


def load_table(nu):
    """CT-QMC against temperature at filling -nu: temperatures (K), w, A[n_T, n_w] as stored (negative filling)."""
    folder, fname = TABLES[nu]
    d = np.loadtxt(tc.data_dir() / "theory/qmc" / folder / fname)
    d = d[np.lexsort((d[:, 1], d[:, 0]))]
    T, start, count = np.unique(d[:, 0], return_index=True, return_counts=True)
    w = d[start[0]:start[0] + count[0], 1].copy()
    assert np.all(count == len(w)) and np.array_equal(d[:, 1], np.tile(w, len(T))), "not a full temperature x energy grid"
    return T, w, d[:, 2].reshape(len(T), len(w))


def at_temperature(T, A, T0):
    """Linear interpolation in temperature between the bracketing rows; None outside the table (no extrapolation)."""
    if T0 < T[0] - 1e-6 or T0 > T[-1] + 1e-6:
        return None, None
    j = int(np.clip(np.searchsorted(T, T0, side="right") - 1, 0, len(T) - 2))
    t = float(np.clip((T0 - T[j]) / (T[j + 1] - T[j]), 0.0, 1.0))
    return (1 - t) * A[j] + t * A[j + 1], dict(T_lo=float(T[j]), T_hi=float(T[j + 1]), weight_hi=round(t, 4))


def mirror(w, A):
    """Particle-hole image: A(+nu, w) = A(-nu, -w)."""
    return -w[::-1], np.atleast_2d(A)[:, ::-1]


res = dict(protocol=stamp["prereg_sha256"], note="secondary, descriptive; three fillings; cannot establish a transfer", fits={str(k): v for k, v in fits.items()},
           tables={}, checks=dict(mirror_in_cascade_maps={}, table_against_cascade_map={}), rows=[])
tabs = {nu: load_table(nu) for nu in TABLES}
for nu, (T, w, A) in tabs.items():
    res["tables"][str(nu)] = dict(file="/".join(TABLES[nu]), stored_filling=-nu, n_T=int(len(T)), T_min=float(T[0]), T_max=float(T[-1]),
                                  has_5p8=bool(np.any(np.abs(T - 5.8) < 1e-3)), T_first=[round(float(x), 3) for x in T[:8]], n_w=int(len(w)))

# check (i): the energy mirror inside the cascade maps, at the same fillings
for Tc in (11.6, 46.4):
    nuq, wq, Aq = tc.load_qmc(Tc)
    for nu in TABLES:
        rp, _ = tc.interp_rows(nuq, Aq, [nu], max_gap=tc.QMC_MAX_GAP); rm, _ = tc.interp_rows(nuq, Aq, [-nu], max_gap=tc.QMC_MAX_GAP)
        wm, Am = mirror(wq, rm)
        res["checks"]["mirror_in_cascade_maps"][f"T{Tc}_nu{nu}"] = r4(tc.tv_rows(tc.to_eval(rp, wq), tc.to_eval(Am, wm))[0])
# check (ii): the temperature table at 11.6 K and 46.4 K against the cascade map at the same (negative) filling, no mirror involved
for Tc in (11.6, 46.4):
    nuq, wq, Aq = tc.load_qmc(Tc)
    for nu, (T, w, A) in tabs.items():
        row, how = at_temperature(T, A, Tc)
        rm, _ = tc.interp_rows(nuq, Aq, [-nu], max_gap=tc.QMC_MAX_GAP)
        res["checks"]["table_against_cascade_map"][f"T{Tc}_nu{-nu}"] = None if row is None else dict(
            cost=r4(tc.tv_rows(tc.to_eval(row, w), tc.to_eval(rm, wq))[0]), interpolation=how)

# main: IPT at each temperature, corrected with parameters learned elsewhere, against the mirrored table
ipt = {T: tc.Source(tc.load_ipt(T)) for T in (6.0, 11.6, 23.2, 46.4)}
for Tt in (6.0, 23.2, 11.6, 46.4):
    for nu, (T, w, A) in tabs.items():
        row, how = at_temperature(T, A, Tt)
        rec = dict(T=Tt, nu=nu, role="third temperature" if Tt in (6.0, 23.2) else "reference (a learning temperature)")
        if row is None:
            rec["skipped"] = f"{Tt} K is outside the table ({T[0]:.2f}-{T[-1]:.1f} K); no extrapolation"
        elif not ipt[Tt].has_row([nu])[0]:
            rec["skipped"] = "IPT did not converge at this filling"
        else:
            wm, Am = mirror(w, row)
            Q = tc.to_eval(Am, wm)
            rec["interpolation"] = how
            for Tl in (11.6, 46.4):
                rec[f"learned_at_{Tl}"] = {m: r4(tc.tv_rows(ipt[Tt].predict(m, fits[Tl][m], [nu])[0], Q)[0]) for m in ("C0", "C1", "C2", "C3")}
            for Tp in (11.6, 46.4):                                   # persistence from a learning temperature, same table
                if abs(Tp - Tt) > 1e-6:
                    rp, _ = at_temperature(T, A, Tp)
                    rec[f"P_from_{Tp}"] = r4(tc.tv_rows(tc.to_eval(mirror(w, rp)[1], wm), Q)[0])
        res["rows"].append(rec)

third = [r for r in res["rows"] if r["role"] == "third temperature" and "skipped" not in r]
res["summary"] = {f"learned_at_{Tl}": dict(n=len(third), mean={m: r4(np.mean([r[f"learned_at_{Tl}"][m] for r in third])) for m in ("C0", "C1", "C2", "C3")},
                                           C1_below_C0=int(sum(r[f"learned_at_{Tl}"]["C1"] < r[f"learned_at_{Tl}"]["C0"] for r in third)),
                                           C3_below_C0=int(sum(r[f"learned_at_{Tl}"]["C3"] < r[f"learned_at_{Tl}"]["C0"] for r in third)),
                                           C3_below_C1=int(sum(r[f"learned_at_{Tl}"]["C3"] < r[f"learned_at_{Tl}"]["C1"] for r in third)))
                  for Tl in (11.6, 46.4)}
res["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
(tc.OUT / "third_temperature.json").write_text(json.dumps(res, indent=1))
print("tables:", json.dumps(res["tables"]))
print("check (i) mirror inside the cascade maps:", res["checks"]["mirror_in_cascade_maps"])
print("check (ii) table against cascade map:", json.dumps(res["checks"]["table_against_cascade_map"]))
for r in res["rows"]:
    print(r["T"], "K nu", r["nu"], "|", r.get("skipped") or " ".join(f"learned at {Tl}: " + " ".join(f"{m} {r[f'learned_at_{Tl}'][m]:.3f}" for m in ("C0", "C1", "C2", "C3")) for Tl in (11.6, 46.4))
          + " | " + " ".join(f"{k} {v}" for k, v in r.items() if k.startswith("P_from")) + f" | {r['interpolation']}")
print("summary:", json.dumps(res["summary"]))
