# Frozen analysis of the portability study (executed by `run.py analyze`; uses a, out, jd, CENTRE from run.py).
# Gates and thresholds are those of PROTOCOL.md. The measured angles enter only through --labels, at the very end.
import hashlib, json
from pathlib import Path
import numpy as np

ctl = [json.loads((out / f"controls_panel{g}.json").read_text()) for g in range(4) if (out / f"controls_panel{g}.json").exists()]
real = json.loads((out / "real_label_free.json").read_text())
S = dict(coverage=dict(control_geometries=[c["panel"] for c in ctl], n_control_geometries=len(ctl)))
th = lambda r, v: r["est"][v]["mean"][0]

# ---- K1: retention on off-grid IPT with known angle (in range 1.00-1.10), all available geometries ----------------
K1 = {}
for v in ("plain", "proj_all", "plac_all"):
    R = [r for c in ctl for r in c["records"] if r["kind"] == "offgrid"]
    t = np.array([r["truth"][0] for r in R]); e = np.array([th(r, v) for r in R])
    K1[v] = dict(n=len(R), slope=float(np.polyfit(t, e, 1)[0]), mae=float(np.abs(e - t).mean()), bias=float((e - t).mean()),
                 mae_by_geometry={c["panel"]: float(np.mean([abs(th(r, v) - r["truth"][0]) for r in c["records"] if r["kind"] == "offgrid"])) for c in ctl},
                 mae_eps=float(np.mean([abs(r["est"][v]["mean"][1] - r["truth"][1]) for r in R])),
                 mae_w0w1=float(np.mean([abs(r["est"][v]["mean"][2] - r["truth"][2]) for r in R])))
    B = [r for c in ctl for r in c["records"] if r["kind"] == "boundary"]
    K1[v]["boundary_mean_estimate_by_truth"] = {f"{tt:.2f}": float(np.mean([th(r, v) for r in B if abs(r["truth"][0] - tt) < 1e-9]))
                                                for tt in sorted({r["truth"][0] for r in B})}
lam = K1["proj_all"]["slope"] / K1["plain"]["slope"]
G1 = bool(K1["proj_all"]["slope"] >= 0.75 * K1["plain"]["slope"] and K1["proj_all"]["mae"] <= K1["plain"]["mae"] + 0.010)
S["K1_retention"] = dict(K1, slope_ratio_lambda=float(lam), placebo_slope_ratio=float(K1["plac_all"]["slope"] / K1["plain"]["slope"]), gate_G1=G1)

# ---- K2: held-out solver family at the reference material (target 1.05) --------------------------------------------
TESTS = {"qmc|D=HF,HF2": ("qmc_total", "proj_hf", "plac_hf"), "hf|D=QMC": ("hf_total", "proj_q", "plac_q"),
         "hf2|D=QMC": ("hf2_total", "proj_q", "plac_q")}
K2 = {}
for name, (kind, pv, cv) in TESTS.items():
    R = [r for c in ctl for r in c["records"] if r["kind"] == kind]
    I = [r for c in ctl for r in c["records"] if r["kind"] == "ipt_total"]
    row = dict(n=len(R))
    for lab_, v in (("plain", "plain"), ("projected", pv), ("placebo", cv), ("in_sample_all", "proj_all")):
        e = np.array([th(r, v) for r in R]) - CENTRE
        row[lab_] = dict(mean_abs=float(np.abs(e).mean()), bias=float(e.mean()), sd=float(e.std()),
                         eps_mean=float(np.mean([r["est"][v]["mean"][1] for r in R])),
                         by_geometry={c["panel"]: float(np.mean([th(r, v) - CENTRE for r in c["records"] if r["kind"] == kind])) for c in ctl})
        row[lab_]["matched_ipt_bias"] = float(np.mean([th(r, v) for r in I]) - CENTRE)
    K2[name] = row
A = {k: float(np.mean([K2[t][k]["mean_abs"] for t in TESTS])) for k in ("plain", "projected", "placebo", "in_sample_all")}
G2 = bool(A["projected"] <= 0.5 * A["plain"] and A["projected"] <= A["placebo"] - 0.002)
S["K2_held_out_solver"] = dict(tests=K2, mean_abs_over_tests=A, ratio_projected_to_plain=A["projected"] / A["plain"], gate_G2=G2,
                               break_even_distance_from_centre=A["projected"],
                               note="an estimator with this held-out-solver error beats the constant centre only for devices "
                                    "further than break_even_distance from the centre, and only inside the validated domain")

# ---- G3: label-free domain test on every measured scan --------------------------------------------------------------
G3 = {}
for c in ctl:
    key = c["panel"]
    sim = [r["est"]["proj_all"]["best_misfit"] for r in c["records"] if r["kind"] in ("qmc_total", "hf_total", "hf2_total")]
    simp = [r["est"]["plain"]["best_misfit"] for r in c["records"]]
    P = real["panels"][key]
    m = {v: P[v]["best_misfit"] for v in ("plain", "proj_all", "plac_all")}
    G3[key] = dict(misfit=m, sim_max_projected_misfit_solver_controls=float(max(sim)), sim_max_plain_misfit_all_controls=float(max(simp)),
                   solver_minus_placebo_reduction=float(m["plac_all"] - m["proj_all"]),
                   inside_simulated_range=bool(m["proj_all"] <= max(sim)), solver_beats_placebo=bool(m["proj_all"] < m["plac_all"]))
    G3[key]["pass"] = bool(G3[key]["inside_simulated_range"] and G3[key]["solver_beats_placebo"])
S["G3_domain_label_free"] = dict(scans=G3, n_pass=int(sum(v["pass"] for v in G3.values())), n_scans=len(real["panels"]),
                                 missing=[k for k in real["panels"] if k not in G3])

# ---- label-free summary of the measured scans ------------------------------------------------------------------------
keys = list(real["panels"])
est = {v: {k: real["panels"][k][v]["mean"] for k in keys} for v in ("plain", "proj_all", "plac_all")}
est["shrink_pred"] = {k: [CENTRE + lam * (est["plain"][k][0] - CENTRE)] for k in keys}
S["real_estimates"] = {v: {k: dict(mean=est[v][k], sd_boot=real["panels"][k][v]["sd_boot"] if v in real["panels"][k] else None)
                           for k in keys} for v in est}
S["real_devices"] = real["devices"]
S["parity"] = real["parity"]

# ---- scored comparison (only if --labels is given; nothing above depends on it) -------------------------------------
if a.labels:
    L = json.loads(Path(a.labels).read_text())
    truth = np.array([float(L[k.split("/")[0]]) for k in keys])
    dsn = [k.split("/")[0] for k in keys]
    devs = list(dict.fromkeys(dsn))

    def score(x):
        x = np.asarray(x, float); e = np.abs(x - truth)
        bd = {d: float(np.mean([e[i] for i in range(len(keys)) if dsn[i] == d])) for d in devs}
        span = {d: float(np.ptp([x[i] for i in range(len(keys)) if dsn[i] == d])) for d in devs}
        mean = {d: float(np.mean([x[i] for i in range(len(keys)) if dsn[i] == d])) for d in devs}
        return dict(estimates=x.tolist(), abs_error=e.tolist(), mae=float(e.mean()), by_device=bd, span=span, avg_span=float(np.mean(list(span.values()))),
                    contrast_second_minus_first=float(mean[devs[1]] - mean[devs[0]]))

    sc = {v: score([est[v][k][0] for k in keys]) for v in ("plain", "proj_all", "plac_all", "shrink_pred")}
    sc["constant_centre"] = score([CENTRE] * len(keys))
    for mode in ("joint", "average"):
        for v in ("plain", "proj_all"):
            sc[f"device_{mode}_{v}"] = score([real["devices"][d][v][mode]["mean"][0] if mode == "joint" else real["devices"][d][v][mode][0] for d in dsn])
    sealed = sc["plain"]; p_ = sc["proj_all"]
    true_contrast = float(L[devs[1]] - L[devs[0]])
    R = dict(R1_beats_sealed=bool(p_["mae"] < sealed["mae"]), R2_beats_constant=bool(p_["mae"] < sc["constant_centre"]["mae"]),
             R3_no_device_worse=bool(all(p_["by_device"][d] <= sealed["by_device"][d] for d in devs)),
             R4_span_not_larger=bool(p_["avg_span"] <= sealed["avg_span"]),
             R5_contrast_larger_and_beats_placebo=bool(p_["contrast_second_minus_first"] > sealed["contrast_second_minus_first"] and p_["mae"] < sc["plac_all"]["mae"]),
             R6_beats_shrinkage_prediction=bool(p_["mae"] < sc["shrink_pred"]["mae"]))
    all_g3 = bool(S["G3_domain_label_free"]["n_pass"] == len(keys))
    verdict = "TRANSPORTABLE" if (G1 and G2 and all_g3 and all(R.values())) else "ABSTAIN"
    covered = [i for i, k in enumerate(keys) if G3.get(k, {}).get("pass")]
    S["scored"] = dict(labels=L, true_contrast=true_contrast, methods=sc, real_gates=R, gates=dict(G1=G1, G2=G2, G3_all_scans=all_g3),
                       verdict=verdict, failing=[k for k, v in dict(G1=G1, G2=G2, G3_all_scans=all_g3, **R).items() if not v],
                       covered_scans=[keys[i] for i in covered], coverage=len(covered) / len(keys),
                       mae_projected_on_covered=float(np.mean([p_["abs_error"][i] for i in covered])) if covered else None,
                       mae_constant_on_covered=float(np.mean([sc["constant_centre"]["abs_error"][i] for i in covered])) if covered else None)
S["sha256_inputs"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("controls_panel*.json")) + [out / "real_label_free.json"]}
(out / ("summary.json" if a.labels else "summary_label_free.json")).write_text(jd(S))
print(jd({k: S[k] for k in S if k not in ("real_devices", "sha256_inputs")}))
