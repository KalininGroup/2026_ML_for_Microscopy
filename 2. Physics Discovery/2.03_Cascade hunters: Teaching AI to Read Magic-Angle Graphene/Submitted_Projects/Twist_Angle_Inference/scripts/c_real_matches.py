"""Generate blind best-match cascades and fitted axes for all real STM dI/dV panels.

    ./.venv/bin/python scripts/c_real_matches.py
"""
import csv
from pathlib import Path
import cascade_hunters as ch
import numpy as np
from ch_team.inference import canonical_grid, infer_diagnostics

PANELS = (
    ("wong2020", "fig1c_low_res"),
    ("wong2020", "fig1c_high_res"),
    ("wong2020", "fig3a"),
    ("oh2021", "fig1c"),
    ("choi2021natphys", "fig4a"),
    ("zhang2026", "fig1b"),
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "c_real_matches.csv"
OUT_40 = Path(__file__).resolve().parents[1] / "docs" / "c_real_matches_40mV.csv"


def main():
    E_grid, _ = canonical_grid()
    mask_40 = np.abs(E_grid) <= 40.0
    rows = []
    for ds, pan in PANELS:
        e = ch.load_experiment(ds, pan)
        cal = dict(e["panel_meta"]["gate_to_filling"])
        # Blind input: pass only arrays and gate_to_filling calibration (never twist_angle_*).
        pe = dict(
            bias=e["bias"],
            gate=e["gate"],
            didv=e["didv"],
            panel_meta={"gate_to_filling": cal},
        )
        v_cnp_nom = float(cal.get("V_g_cnp", cal.get("V_g_cnp_at_Vb0", 0.0)))
        dv_nom = float(cal["V_per_nu"])

        configs = (
            ("pinned", dict(dv_rel_tol=0.01, vcnp_tol=0.05 * dv_nom), "authors_pinned(dv+-1%,vcnp+-0.05nu)+fitted_bias_nl"),
            ("free", {}, "authors_centered_free(dv+-15%)+fitted_bias_nl"),
            ("pinned_40mV", dict(dv_rel_tol=0.01, vcnp_tol=0.05 * dv_nom, pixel_mask=mask_40), "authors_pinned(dv+-1%,vcnp+-0.05nu,|E|<=40mV)"),
        )
        for mode, kw, axes_src in configs:
            pred, ax, diag = infer_diagnostics(pe, **kw)
            max_p = max(pred.posterior.values())
            at_bound = ";".join(diag["at_bound"]) if diag["at_bound"] else "none"
            rows.append(
                {
                    "dataset": ds,
                    "panel": pan,
                    "mode": mode,
                    "cascade": pred.cascade,
                    "theta": f"{pred.theta:.2f}",
                    "eps": f"{pred.eps:.0f}",
                    "w0w1": f"{pred.w0w1:.1f}",
                    "max_p": f"{max_p:.4f}",
                    "r_star": f"{diag['r_star']:.4f}",
                    "at_bound": at_bound,
                    "v_cnp": f"{ax.v_cnp:.4f}",
                    "dv_per_nu": f"{ax.dv_per_nu:.4f}",
                    "c_nl": f"{ax.c_nl:.5f}",
                    "de0": f"{ax.de0:.4f}",
                    "gamma_tip": f"{ax.gamma_tip:.4f}",
                    "v_cnp_nom": f"{v_cnp_nom:.4f}",
                    "dv_per_nu_nom": f"{dv_nom:.4f}",
                    "axes_source": axes_src,
                }
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    rows_40 = [dict(r, mode="pinned") for r in rows if r["mode"] == "pinned_40mV"]
    with open(OUT_40, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_40)

    print(f"wrote {OUT} ({len(rows)} rows) and {OUT_40} ({len(rows_40)} rows)")
    print(OUT.read_text())


if __name__ == "__main__":
    main()
