"""First-order hybrid-functional correction of the DFT thresholds (dft_hse_frames.py output, FUNC=pbe0tc).
For each below-threshold PBE kick, the potential-energy rise from the start to the turning point,
ΔE = E(turning point) - E(start), with PBE and with PBE0 (truncated Coulomb) on the same frames. Estimated hybrid
threshold = PBE threshold + (ΔE_PBE0 - ΔE_PBE): the hybrid's extra cost of reaching the same geometry. Same path
assumed (the path would change a little with the hybrid). -> hybrid_shift.json"""
import json, glob
CASES = {"dft_si_nb_p_ot_15.43": ("C next to Si, +z", (15.43, 15.75), (14.91, 17.89)),
         "dft_si_nb_m_ot_18.8": ("C next to Si, -z", (18.80, 19.12), (16.65, 19.63)),
         "dft_pristine_p_ot_23.19": ("pristine C, +z", (23.19, 23.50), (20.90, 21.01))}
out = {}
for name, (lab, thr, exp) in CASES.items():
    rows = [r for f in glob.glob(f"dft_out/pbe0tc_{name}_*.json") for r in json.load(open(f))["rows"] if r.get("conv_hse")]
    rows = {r["frame"]: r for r in rows}
    if 0 not in rows or len(rows) < 2: print(f"{lab}: not complete ({sorted(rows)})"); continue
    tp = max(k for k in rows if k > 0); a, b = rows[0], rows[tp]
    dpbe, dhyb = b["E_pbe"] - a["E_pbe"], b["E_hse"] - a["E_hse"]; sh = dhyb - dpbe
    est = (thr[0] + sh, thr[1] + sh)
    out[lab] = dict(turning_frame_fs=tp, dE_pbe=dpbe, dE_pbe0=dhyb, shift=sh, pbe_threshold=thr, pbe0_estimate=est, experiment_95=exp)
    print(f"{lab:18s} turning point {tp} fs: ΔE PBE {dpbe:6.2f}, PBE0 {dhyb:6.2f} eV -> shift {sh:+.2f} eV; "
          f"threshold PBE {thr[0]:.2f}-{thr[1]:.2f} -> PBE0 ≈ {est[0]:.2f}-{est[1]:.2f} eV (experiment {exp[0]:.2f}-{exp[1]:.2f})")
json.dump(out, open("hybrid_shift.json", "w"), indent=1)
