"""Template-free gate axis on every real STM panel with a published calibration. Lab log entry 18.

    PYTHONPATH=src python scripts/real_gate_axis.py

Runs `realaxes.fit_gate_axis` on each panel and compares with the paper's gate-to-filling
calibration (read off figure tick labels by the organisers, ~0.5 V accuracy). The rules in
realaxes.py were set while looking at the five 'dev' panels; the three 'held-out' panels were run
once, after freezing the file. Pass criterion, fixed before the held-out run: lever arm within 3 %
of the paper, or a refusal with a stated reason. A confident wrong answer is the failure.

The panel loader is `cascade_hunters.load_experiment`; on merge this should go through D's
`realdata.build_pe` instead, which owns the panel contract (D-022 on D's branch).
"""
import cascade_hunters as ch
from ch_team.realaxes import fit_gate_axis

PANELS = [("dev", "wong2020", "fig1c_low_res"), ("dev", "wong2020", "fig1c_high_res"),
          ("dev", "oh2021", "fig1c"), ("dev", "choi2021natphys", "fig4a"), ("dev", "zhang2026", "fig1b"),
          ("held-out", "wong2020", "fig3a"), ("held-out", "wong2020", "fig3b"), ("held-out", "oh2021", "fig1d")]


def main():
    print(f"{'set':<9} {'panel':<30} {'verdict':<12} {'dv fit':>14} {'dv paper':>9} {'err':>7} "
          f"{'v_cnp fit':>9} {'paper':>6}  reason")
    for split, ds, panel in PANELS:
        e = ch.load_experiment(ds, panel)
        c = e["panel_meta"]["gate_to_filling"]
        v0 = c.get("V_g_cnp", c.get("V_g_cnp_at_Vb0"))
        dv0 = c["V_per_nu"]
        a = fit_gate_axis(e)
        if a.dv_per_nu:
            fit = f"{a.dv_per_nu:.3f}±{a.sigma['dv_per_nu']:.3f}"
            err = f"{100 * (a.dv_per_nu / dv0 - 1):+.1f}%"
            cnp = f"{a.v_cnp:.2f}"
        else:
            fit, err, cnp = "-", "-", "-"
        print(f"{split:<9} {ds + '/' + panel:<30} {a.verdict:<12} {fit:>14} {dv0:>9.3f} {err:>7} "
              f"{cnp:>9} {v0:>6.2f}  {a.reason}")


if __name__ == "__main__":
    main()
