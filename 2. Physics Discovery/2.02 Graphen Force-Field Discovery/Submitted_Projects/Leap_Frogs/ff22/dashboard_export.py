"""Export the 2.2 results as small JSON files ({rows, meta}) for the results dashboard (Claude artifact).
Reads only files in ff22/ (and curta_out/ for the GPU threshold runs); writes dashboard/*.json. Run from ff22/."""
import json, pickle, pathlib, re, numpy as np
from mf import emax

SRC = pathlib.Path(__file__).read_text()
OUT = pathlib.Path("dashboard"); OUT.mkdir(exist_ok=True)


def save(name, rows, inputs):
    meta = [{"label": "dashboard_export.py", "value": SRC, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)}]
    json.dump({"rows": rows, "meta": meta}, open(OUT / f"{name}.json", "w"), indent=1)
    print(name, len(rows), "rows")


r3 = lambda x: round(float(x), 3)
dyn = json.load(open("dynamics.json"))["results"]

# 1. displacement thresholds E_d (eV)
def md(path):
    j = json.load(open(path)); return j["threshold"], j
thr = [
    ("video_jump", "Video: C next to 3-fold Si (clear jumps)", "video", *dyn["3f: clear jump 1.1-2.9 Å"]["Ed_68"],
     dyn["3f: clear jump 1.1-2.9 Å"]["Ed_C_neighbour_eV"], "dynamics.json (dynamics.py, McKinley-Feshbach, 300 K)"),
    ("video_jumploss", "Video: C next to 3-fold Si (jump or loss)", "video", *dyn["3f: jump or loss >1.1 Å"]["Ed_68"],
     dyn["3f: jump or loss >1.1 Å"]["Ed_C_neighbour_eV"], "dynamics.json (dynamics.py)"),
]
for key, path, label in [("mace_sinb_p", "curta_out/md_thr_si_nb_p.json", "MACE: C next to Si, kick toward Si side (+z)"),
                         ("mace_sinb_m", "curta_out/md_thr_si_nb_m.json", "MACE: C next to Si, kick away from Si (-z)"),
                         ("mace_pristine", "md_thr_pristine_p.json", "MACE: pristine graphene C (+z)")]:
    (lo, hi), _ = md(path)
    thr.append((key, label, "mace", lo, hi, (lo + hi) / 2, f"{path} (md_threshold.py, MACE-MP-0 medium, 0 K NVE)"))
for key, path, label, grp, how in [
        ("gfn2_pristine", "md_thr_gfn2_pristine_p.json", "GFN2-xTB: pristine graphene C (+z)", "xtb", "md_threshold.py CALC=gfn2, tblite, 0 K NVE"),
        ("dft_pristine", "dft_out/md_thr_dft_pristine_p_ot.json", "DFT (PBE): pristine graphene C (+z)", "dft", "dft_threshold.py SCF=ot, CP2K PBE, 0 K NVE"),
        ("dft_sinb_p", "dft_out/md_thr_dft_si_nb_p_ot.json", "DFT (PBE): C next to Si, toward Si side (+z)", "dft", "dft_threshold.py SCF=ot, CP2K PBE"),
        ("dft_sinb_m", "dft_out/md_thr_dft_si_nb_m_ot.json", "DFT (PBE): C next to Si, away from Si (-z)", "dft", "dft_threshold.py SCF=ot, CP2K PBE")]:
    if not pathlib.Path(path).exists(): continue
    (lo, hi), _ = md(path)
    if hi is None: continue
    thr.append((key, label, grp, lo, hi, (lo + hi) / 2, f"{path} ({how})"))
thr.append(("exp_pristine", "Experiment: pristine graphene C", "literature", 21.1, 21.1, 21.1,
            "Meyer et al., PRL 108, 196102 (2012)"))
save("thresholds", [dict(id=k, label=l, group=g, E_lo=r3(a), E_hi=r3(b), E_mid=r3(m), source=s)
                    for k, l, g, a, b, m, s in thr],
     ["dynamics.json", "curta_out/md_thr_si_nb_p.json", "curta_out/md_thr_si_nb_m.json", "md_thr_pristine_p.json",
      "md_thr_gfn2_pristine_p.json", "dft_out/md_thr_dft_*_ot.json (when done)"])

# 2. beam and dose constants
vrms = np.sqrt(8.617e-5 * 300 * 1.602e-19 / (12.011 * 1.6605e-27))
save("beam", [
    dict(name="E_max", label="Max. energy a 100 kV electron gives a C atom at rest", value=r3(emax(1e5, 12.011)), unit="eV", source="mf.py emax"),
    dict(name="E_max_2vrms", label="Same, C moving toward the beam at 2 v_rms (300 K)", value=r3(emax(1e5, 12.011, 2 * vrms)), unit="eV", source="mf.py emax"),
    dict(name="dose", label="Electron dose per frame", value=round(json.load(open("dynamics.json"))["dose_e_per_A2_frame"]), unit="e/Å²", source="dynamics.json (20 pA, 33.5 s/frame)"),
], ["mf.py", "dynamics.json"])

# 3. MD bisection runs
rows = []
for case, path, label in [("si_nb_p", "curta_out/md_thr_si_nb_p.json", "C next to Si, +z"),
                          ("si_nb_m", "curta_out/md_thr_si_nb_m.json", "C next to Si, -z"),
                          ("pristine_p", "md_thr_pristine_p.json", "Pristine C, +z")]:
    (lo, hi), j = md(path)
    for i, r in enumerate(j["runs"]):
        rows.append(dict(case=case, label=label, run=i + 1, E=r3(r["E"]), event=r["event"], thr_lo=lo, thr_hi=hi))
save("md_runs", rows, ["curta_out/md_thr_si_nb_p.json", "curta_out/md_thr_si_nb_m.json", "md_thr_pristine_p.json"])

# 4. jump probability per frame, by Si type and criterion
rows = []
for k, v in dyn.items():
    t, crit = k.split(": ", 1)
    rows.append(dict(key=k, si_type={"3f": "3-fold", "4f+": "4-fold+", "edge": "edge"}[t], criterion=crit, n=v["n"],
                     p=r3(v["p"]), p_lo=r3(v["p68"][0]), p_hi=r3(v["p68"][1]), sigma_b=round(v["sigma_si_b"], 1),
                     sigma_lo=round(v["sigma_si_68"][0], 1), sigma_hi=round(v["sigma_si_68"][1], 1)))
save("jump_p", rows, ["dynamics.json"])

# 5. frame-to-frame displacement: C noise vs Si
cn = np.load("c_noise.npz")["d"]; D = pickle.load(open("si_disp.pkl", "rb"))
pops = {"C_noise": cn, "Si_3f": np.array(D["3f"])[:, 1], "Si_edge": np.array(D["edge"])[:, 1], "Si_4f": np.array(D["4f+"])[:, 1]}
edges = np.r_[np.geomspace(0.02, 1.1, 15)[:-1], np.geomspace(1.1, 4.0, 7)]
rows = []
for i in range(len(edges) - 1):
    row = dict(bin=i, lo=r3(edges[i]), hi=r3(edges[i + 1]), mid=r3(np.sqrt(edges[i] * edges[i + 1])))
    for k, d in pops.items():
        row[k] = round(float(((d >= edges[i]) & (d < edges[i + 1])).mean() / np.log10(edges[i + 1] / edges[i])), 4)
    rows.append(row)
save("disp_hist", rows, ["c_noise.npz", "si_disp.pkl"])
save("disp_summary", [dict(population=k, label=l, n=int(len(pops[k])), median=r3(np.median(pops[k])),
                           frac_gt_0p5=r3((pops[k] > 0.5).mean()), frac_gt_1p1=round(float((pops[k] > 1.1).mean()), 4))
                      for k, l in [("C_noise", "C atoms (noise reference)"), ("Si_3f", "3-fold Si"),
                                   ("Si_4f", "4-fold Si"), ("Si_edge", "Edge Si")]], ["c_noise.npz", "si_disp.pkl"])

# 6. image-space fit of the Si-C length and r0
fe = json.load(open("fit_exp_r4.5.json")); fr = json.load(open("fit_si_r0.json"))
save("sic_fit", [dict(d_proj=r3(fe["d_proj"]), d_sd=r3(fe["d_sd"]), d_lo=r3(fe["d_lo"]), d_hi=r3(fe["d_hi"]), n=fe["n"],
                      r0=r3(fr["d"]["r0_SiC"]), r0_lo=r3(fr["lo"]["r0_SiC"]), r0_hi=r3(fr["hi"]["r0_SiC"]),
                      mace_d_proj=fr["mace"]["Si_sub3"]["SiC_proj"])], ["fit_exp_r4.5.json", "fit_si_r0.json"])
rows = []
for f, label in [("fit_exp_r4.5.json", "Main fit: strict Si set, fit disc 4.5 Å"), ("fit_exp_r3.json", "Fit disc 3.0 Å"),
                 ("fit_exp_loose_r4.5.json", "Looser Si selection, 4.5 Å"), ("fit_exp_loose_r3.json", "Looser Si selection, 3.0 Å"),
                 ("fit_exp_ev_r4.5.json", "Even frames only"), ("fit_exp_od_r4.5.json", "Odd frames only"),
                 ("fit_exp_tr_r4.5.json", "Frames 0-39 only"),
                 ("fit_exp_synth_mace_r4.5.json", "Control: synthetic MACE image (truth 1.582 Å)"),
                 ("fit_exp_synth_flat_r4.5.json", "Control: synthetic flat image (truth 1.599 Å)")]:
    j = json.load(open(f)); rows.append(dict(file=f, variant=label, d_proj=r3(j["d_proj"]), d_sd=r3(j["d_sd"]), n=j["n"]))
save("fit_variants", rows, [r["file"] for r in rows])
c0 = min(fe["chi2"])
save("chi2_profile", [dict(family=f, d_proj=r3(d), rel_chi2_pct=round((c / c0 - 1) * 100, 3))
                      for f, ds, cs in [("buckled", fe["ds"], fe["chi2"]), ("flat", fe["ds_flat"], fe["chi2_flat"])]
                      for d, c in zip(ds, cs)], ["fit_exp_r4.5.json"])
save("geometry", [dict(model=m, SiC_3D=g["Si_sub3"]["SiC_3D"], SiC_proj=g["Si_sub3"]["SiC_proj"], height=g["Si_sub3"]["height"])
                  for m, g in [("Fitted law (r0 low)", fr["lo"]), ("Fitted law (r0 best)", fr["d"]),
                               ("Fitted law (r0 high)", fr["hi"]), ("MACE-MP-0", fr["mace"])]], ["fit_si_r0.json"])

# 7. Morse pair terms
pm = json.load(open("params_mace.json"))["mace_vff"]
save("morse", [dict(pair="C-C", D=r3(pm["D_CC"]), a=r3(pm["a_CC"]), r0=r3(pm["r0_CC"]), r0_lo=r3(pm["r0_CC"]), r0_hi=r3(pm["r0_CC"]),
                    source="params_mace.json (force-matched to MACE)"),
               dict(pair="Si-C", D=r3(pm["D_SiC"]), a=r3(pm["a_SiC"]), r0=r3(fr["d"]["r0_SiC"]), r0_lo=r3(fr["lo"]["r0_SiC"]),
                    r0_hi=r3(fr["hi"]["r0_SiC"]), source="D, a: params_mace.json; r0: fit_si_r0.json (image fit)")],
     ["params_mace.json", "fit_si_r0.json"])

# 12. angle-resolved MD thresholds (Curta array) and the predicted jump probability (ed_angle.py)
ang = []
for f in sorted(pathlib.Path("curta_out").glob("md_thr_si_nb_[pm]*.json")):
    if "_T" in f.name: continue  # 200 fs convergence runs: section 13
    j = json.load(open(f)); lo, hi = j["threshold"]; s = "+z" if j["dir"] > 0 else "-z"
    t, p = j.get("theta", 0.0), j.get("phi", 0.0)
    toward = {0: "toward Si", 90: "sideways", 180: "away from Si"}.get(int(p), f"phi {p:g}") if t > 0 else "straight"
    ang.append(dict(key=f"{s} t{t:g} f{p:g}", side=s, theta=t, phi=p, direction=toward, E_lo=r3(lo),
                    E_hi=None if hi is None else r3(hi), E_mid=r3(lo if hi is None else (lo + hi) / 2), open=hi is None,
                    E_max_cos2=r3(emax(1e5, 12.011) * np.cos(np.radians(t)) ** 2)))
ang.sort(key=lambda r: (r["side"] != "+z", r["theta"], r["phi"]))
save("angles", ang, ["curta_out/md_thr_si_nb_[pm]*.json"])
pred = []
PRED = [("curta_out/ed_angle_si_nb.json", "MACE raw", "120 fs", ""),
        ("curta_out/ed_angle_si_nb_off2.57.json", "MACE + 2.57 eV", "120 fs", ""),
        ("curta_out/ed_angle_si_nb_T200_q.json", "MACE raw", "200 fs + relax", " (200 fs + relax)"),
        ("curta_out/ed_angle_si_nb_T200_q_off2.57.json", "MACE + 2.57 eV", "200 fs + relax", " (200 fs + relax)")]
for fn, model, run, sfx in PRED:
    if not pathlib.Path(fn).exists(): continue
    for kicks, v in json.load(open(fn))["prediction"].items():
        k = "straight kicks only" if kicks.startswith("theta=0") else "angle-resolved"
        pred.append(dict(key=f"{model}: {k}{sfx}", model=model, kicks=k, run=run, sigma_C_b=r3(v["sigma_C_mean_b"]),
                         p_pred=r3(v["p_jump_pred"])))
save("angle_pred", pred, [x[0] for x in PRED])

# 13. convergence: 200 fs MD + FIRE relaxation of the end state vs the 120 fs runs, same directions
conv = []
for f in sorted(pathlib.Path("curta_out").glob("md_thr_*_T200_q.json")):
    j2 = json.load(open(f)); j1 = json.load(open(str(f).replace("_T200_q", "")))
    mid = lambda t: t[0] if t[1] is None else (t[0] + t[1]) / 2
    t, p = j2.get("theta", 0.0), j2.get("phi", 0.0); s = "+z" if j2["dir"] > 0 else "-z"
    d = {0: "toward Si", 90: "sideways", 180: "away from Si"}.get(int(p), f"phi {p:g}") if t > 0 else "straight"
    conv.append(dict(key=f"{j2['case']} {s} t{t:g} f{p:g}", case=j2["case"], side=s, theta=t, direction=d,
                     E_120=r3(mid(j1["threshold"])), E_200q=r3(mid(j2["threshold"])),
                     shift=r3(mid(j2["threshold"]) - mid(j1["threshold"])), open=j2["threshold"][1] is None))
conv.sort(key=lambda r: (r["case"] != "pristine", r["side"] != "+z", r["theta"], r["direction"]))
save("convergence", conv, ["curta_out/md_thr_*_T200_q.json", "curta_out/md_thr_*.json"])

# 14. Joint Bayesian fit v2 (bayes2d.py): Si-site offset delta_Si from the video, pristine offset delta_C from Susi 2016,
#     pristine k = 0 in our movie as a visible fraction eps. Main run: T_eff 410/392 K (MACE phonons), dose known to 20 %.
b2 = json.load(open("bayes2d.json")); DSg = np.round(np.arange(-1.0, 6.0001, 0.05), 3); DCg = np.round(np.arange(-1.0, 9.0001, 0.05), 3)
RULES = [("jump or loss >1.1 Å", "jump or loss"), ("clear jump 1.1-2.9 Å", "clear jump")]
post, summ = [], []
for pname, sfx in [("dose 20 %", ""), ("dose free", " (dose free)")]:
    for key, rule in RULES:
        r = b2["runs"][f"{key} | T 410/392 K | {pname}"]; s_, c_, d_ = r["delta_Si"], r["delta_C"], r["Delta_SiminusC"]
        summ.append(dict(key=rule + sfx, rule=rule, md_run="120 fs", dose=pname, median=r3(s_[2]), lo68=r3(s_[1]), hi68=r3(s_[3]),
                         lo95=r3(s_[0]), hi95=r3(s_[4]), delta_C=r3(c_[2]), delta_C_lo95=r3(c_[0]), delta_C_hi95=r3(c_[4]),
                         Ed_C=r3(r["Ed_C"][2]), diff=r3(d_[2]), diff_lo95=r3(d_[0]), diff_hi95=r3(d_[4]),
                         P_Si_lt_C=r3(r["P_Delta_lt0"]), eps95=r3(r["eps_visible_95"])))
        if sfx: continue
        for grid, pr, lab in [(DSg, r["post_S"], rule)] + ([(DCg, r["post_C"], "pristine δ_C")] if rule == "jump or loss" else []):
            pr = np.array(pr); pr = pr / (pr.sum() * 0.05)
            post += [dict(delta=r3(g), rule=lab, density=round(float(v), 4)) for g, v in zip(grid, pr)
                     if -1 <= g <= 6 and round(g / 0.05, 6) % 1 == 0 and round(g * 100) % 10 == 0]
save("bayes_post", post, ["bayes2d.json (bayes2d.py v2)"])
save("bayes_summary", summ, ["bayes2d.json (bayes2d.py v2)"])

# 14b. Susi et al. 2016 (Nat. Commun. 7, 13040, CC-BY) pristine knock-on data, refitted (susi2016_check.py), and our movie's missing vacancies
sc = json.load(open("susi2016_check.json"))
save("susi_meas", [dict(key=k, isotope=k.split()[0], kV=int(k.split()[1]), N=v["N"], sigma_b=r3(v["sigma"]), lo95=r3(v["lo"]), hi95=r3(v["hi"]))
                   for k, v in sc["measured"].items()], ["susi2016_check.json (susi2016_check.py, susi2016_doses.json from Susi 2016 SI)"])
fm = sc["fits"]["MACE v^2 (T_eff 392 K)"]; ft = sc["fits"]["their v^2 (T_eff 457 K)"]
rows = [dict(key="fit_their", model="Fit, velocity spread as Susi 2016", E_d=r3(ft["Ed_bg"]), lo95=r3(ft["Ed_bg_ci"][0]), hi95=r3(ft["Ed_bg_ci"][1]), dNLL=0.0),
        dict(key="fit_mace", model="Fit, velocity spread from MACE phonons", E_d=r3(fm["Ed_bg"]), lo95=r3(fm["Ed_bg_ci"][0]), hi95=r3(fm["Ed_bg_ci"][1]), dNLL=0.0)]
for k, v in sc["ours"].items():
    E = float(re.search(r"\(([\d.]+)\)", k).group(1))
    rows.append(dict(key=k, model=k.split(" (")[0], E_d=E, lo95=None, hi95=None, dNLL=round(v["MACE v^2 (T_eff 392 K)"]["dNLL"])))
save("susi_fit", rows, ["susi2016_check.json (susi2016_check.py)"])
mv = sc["movie"]; mr = b2["runs"]["jump or loss >1.1 Å | T 410/392 K | dose 20 %"]
save("vacancies", [dict(key="movie", expected=round(mv["expected"], 1), lo95=round(mv["lo"], 1), hi95=round(mv["hi"], 1), observed=mv["observed"],
                        eps95=r3(mr["eps_visible_95"]), eps68=r3(mr["eps_visible_68"]))],
     ["susi2016_check.json", "bayes2d.json"])

# 15. 60 kV check: Si-jump cross-section vs offset delta, MACE angle map + phonon velocity spread, vs Susi 2014
if pathlib.Path("kv60_scan.json").exists():
    k6 = json.load(open("kv60_scan.json"))
    save("kv60_scan", [dict(delta=r["delta"], sigma_Si_b=round(r["sigma_Si_60kV_b"], 5)) for r in k6["rows"]], ["kv60_scan.json (kv60_scan.py)"])
    m6, dn = k6["measured"], k6["delta_needed"]
    save("kv60_needed", [dict(voltage="60 kV (Susi 2014, 38 events)", key="60kV", median=r3(dn["mid"]), lo95=r3(dn["lo"]), hi95=r3(dn["hi"]),
                              sigma_meas_b=m6["sigma"], sigma_lo95=m6["lo95"], sigma_hi95=m6["hi95"])],
         ["kv60_scan.json (kv60_scan.py)"])

# 16. vibration speed out of the plane as an effective temperature (MACE phonons, quantum, 300 K)
ph = json.load(open("phonon_vz.json"))
vib = [("pristine C", ph["pristine"]["C (all) T_eff quantum (K) x,y,z"]),
       ("C next to Si", ph["si_nb"]["C next to Si T_eff quantum (K) x,y,z"]),
       ("Si", ph["si_nb"]["Si T_eff quantum (K) x,y,z"])]
save("vibration", [dict(atom=a, T_inplane=round(t[0], 1), T_z=round(t[2], 1), T_classical=300.0) for a, t in vib], ["phonon_vz.json (phonon_vz.py)"])

# 17. threshold ladder: every method on one axis (ladder.py -> ladder.json)
ld = json.load(open("ladder.json"))
save("ladder", [dict(key=f"{r['method']} | {ld['cases'][r['case']]}", method=r["method"], case=ld["cases"][r["case"]], case_i=r["case"],
                     E_lo=r3(r["E_lo"]), E_hi=None if r["E_hi"] is None else r3(r["E_hi"]), E_mid=r3(r["E_mid"]), bound=r["bound"],
                     note=r.get("note", "lower bound: no event up to this kick" if r["bound"] else ""))
                for r in ld["rows"]], ["ladder.json (ladder.py; numbers from RESULTS.md)"])

# 18. held-out dynamics: class rates from frame pairs 0-23 predict pairs 24-48 (dynamics_heldout.py)
dh = json.load(open("dynamics_heldout.json"))
QN = {"jump": "jump", "lost": "lost", "to_edge": "→ edge", "to_4f+": "→ 4-fold+", "to_3f": "→ 3-fold"}
CN = {"3f": "3-fold", "edge": "edge", "4f+": "4-fold+"}
rows = []
for k, v in dh["checks"].items():
    c, q = k.split(" ", 1)
    rows.append(dict(key=k, si_class=CN[c], quantity=QN[q], label=f"{CN[c]} Si, {QN[q]}", train_p=r3(dh["train"][c][q]), n=v["n"],
                     observed=v["obs"], predicted=round(v["pred"], 1), band_lo=v["band"][0], band_hi=v["band"][1],
                     inside="yes" if v["inside"] else "no"))
save("heldout", rows, ["dynamics_heldout.json (dynamics_heldout.py, split after frame pair 23, 90 % band)"])
P, T = dh["population"], np.array(dh["total"])
rows = []
for b in range(0, 50, 10):
    t = T[b:b + 10].sum()
    rows.append(dict(key=f"{b}-{b + 9}", frames=f"{b}–{b + 9}", si_frames=int(t),
                     frac_3f=r3(sum(P["3f"][b:b + 10]) / t), frac_edge=r3(sum(P["edge"][b:b + 10]) / t),
                     frac_4f=r3(sum(P["4f+"][b:b + 10]) / t), frac_3f_open=r3(sum(P["3f_open"][b:b + 10]) / t)))
save("si_population", rows, ["dynamics_heldout.json (dynamics_heldout.py)"])

# 19. strain field as a buckling probe (strain_buckle.py): buckled minus planar projected shell radii (dropped test)
sb = json.load(open("strain_buckle.json"))
v59 = sb["vff_matched_1.59"]; v62 = sb["vff_matched_1.62"]
rows = []
for i, m in enumerate(sb["mace"]):
    rows.append(dict(key=f"shell {i + 1}", shell=i + 1, r=r3(m["r"]), n=m["n"], mace_diff=r3(m["buckled"] - m["planar"]),
                     vff159_diff=r3(v59["buckled"]["shells"][i][2] - v59["planar"]["shells"][i][2]),
                     vff162_diff=r3(v62["buckled"]["shells"][i][2] - v62["planar"]["shells"][i][2]),
                     cal_err=r3(0.007 * m["r"])))
save("strain_buckle", rows, ["strain_buckle.json (strain_buckle.py); cal_err = 0.7 % scale-calibration error × r"])
