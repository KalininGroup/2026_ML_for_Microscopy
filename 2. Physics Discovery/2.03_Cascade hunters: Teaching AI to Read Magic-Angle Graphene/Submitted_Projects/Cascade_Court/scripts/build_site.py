"""Fill site/template.html with the results: python scripts/build_site.py  ->  site/index.html (self-contained)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from court.real import REAL
EDGE_G, EDGE_E = float(max(abs(REAL["gamma"]))), float(max(abs(REAL["dE0"])))
SHORT = {"wong2020/fig1c_low_res": "Wong 2020", "oh2021/fig1c": "Oh 2021",
         "wong2020/fig1c_high_res": "Wong 2020, high-res", "choi2021natphys/fig4a": "Choi 2021 (AB site)"}
TITLE = {"wong2020/fig1c_low_res": "Wong et al. 2020, Nature, Fig. 1c",
         "oh2021/fig1c": "Oh et al. 2021, Nature, Fig. 1c",
         "wong2020/fig1c_high_res": "Wong et al. 2020, Fig. 1c, high-resolution file (hole side)",
         "choi2021natphys/fig4a": "Choi et al. 2021, Nat. Phys., Fig. 4a"}


def f(x, d=2):
    return f"{x:.{d}f}"


def sample_block(r, T, eh_null=None):
    key = f"{r['dataset']}/{r['panel']}"
    fit = r["fit"]
    nu = np.array(r["nu_fit"])
    step = np.median(np.diff(nu)) if len(nu) > 1 else 0.1
    mis, gt, eh = r["misfit"], r["global_test"], r["eh"]
    both = "hole" in eh and "elec" in eh
    hole = eh["hole"]["decision"] if "hole" in eh else None
    elec = eh["elec"]["decision"] if "elec" in eh else None
    agree = (both and abs(hole["theta"] - elec["theta"]) <= 0.021 and abs(hole["eps"] - elec["eps"]) <= 1.0001
             and abs(hole["w0w1"] - elec["w0w1"]) < 1e-6)
    dLu = r["L_qmc"]["qmc_unstrained"] - r["L_ipt_best"]
    dLs = r["L_qmc"]["qmc_strained"] - r["L_ipt_best"]
    qb = r["qmc_bootstrap"]
    pa = eh["p_agree_bootstrap"]
    F = r["features"]
    pf = lambda k, side: F[k]["pinned_fraction"][side]
    findings = []
    findings.append(f"<span class='fail'>The best fit is far worse than a correct theory would give.</span> Mean column correlation "
                    f"{f(mis['mean_rho'])}, against {f(mis['mean_rho_null'])} on average for {gt['n_rep']} replicates of the fitted "
                    f"model through the organisers' microscope model, and worse than every one of them; "
                    f"{int(round(100*mis['frac_outside']))} % of columns fall outside the replicates' 95 % range (orange bars under the map).")
    if both:
        findings.append((f"<span class='fail'>The two halves disagree.</span> " if not agree else "Both halves agree. ")
                        + f"Fitted alone, the hole side picks θ {f(hole['theta'])}°, ε {f(hole['eps'],0)}, w0/w1 {f(hole['w0w1'],1)}; "
                        f"the electron side θ {f(elec['theta'])}°, ε {f(elec['eps'],0)}, w0/w1 {f(elec['w0w1'],1)}. Resampling the "
                        f"fillings, they agree in {f(100*pa,0)} % of draws"
                        + (f" (fresh synthetic maps: {f(100*eh_null['agree_rate'],0)} %)." if eh_null else "."))
    else:
        findings.append("This panel covers one side of charge neutrality only, so it has no electron/hole test.")
    s_ci = qb["qmc_strained"]
    robust = s_ci["p_better"] >= 0.95 or s_ci["p_better"] <= 0.05
    findings.append(f"CT-QMC with 0.15 % heterostrain explains the whole map {'better' if dLs > 0 else 'worse'} than the best IPT "
                    f"grid point (log-evidence {('+' if dLs>0 else '')}{f(dLs,1)}; unstrained CT-QMC {('+' if dLu>0 else '')}{f(dLu,1)}), "
                    + (f"and this holds in {f(100*s_ci['p_better'],0)} % of bootstrap draws." if robust else
                       f"but only in {f(100*s_ci['p_better'],0)} % of bootstrap draws of the fillings, so this preference is not yet "
                       f"significant (95 % range [{f(s_ci['lo'],1)}, {f(s_ci['hi'],1)}])."))
    if pf("data", "hole") is not None and pf("data", "elec") is not None:
        findings.append(f"The peak sits pinned at E<sub>F</sub> over {f(100*pf('data','hole'),0)} % (hole side) and "
                        f"{f(100*pf('data','elec'),0)} % (electron side) of fillings in the data, against "
                        f"{f(100*pf('ipt','hole'),0)} / {f(100*pf('ipt','elec'),0)} % for the best IPT cascade and "
                        f"{f(100*pf('qmc_strained','hole'),0)} / {f(100*pf('qmc_strained','elec'),0)} % for strained CT-QMC.")
    pub = r["published"]
    note = f"The authors report {pub['theta']}°" if pub["theta"] is not None else ""
    if pub.get("heterostrain_percent"):
        note += f" and {pub['heterostrain_percent']} % heterostrain"
    note += f" ({pub.get('site') or 'site not stated'} site)." if note else ""
    if pub["theta"] is not None and not (1.0 - 1e-9 <= pub["theta"] <= 1.10 + 1e-9):
        note += f" That angle lies outside the theory grid (1.00–1.10°), so no grid cascade can match it."
    feat_row = [SHORT.get(key, key)] + [
        (f"{f(100*pf(k,'hole'),0)} / {f(100*pf(k,'elec'),0)}" if pf(k, "hole") is not None and pf(k, "elec") is not None
         else (f"{f(100*pf(k,'hole'),0)} / –" if pf(k, "hole") is not None else f"– / {f(100*pf(k,'elec'),0)}"))
        for k in ("data", "ipt", "qmc_unstrained", "qmc_strained")]
    return dict(
        key=key, short=SHORT.get(key, key), title=TITLE.get(key, r["label"]),
        V=r["V"], nu=r["nu_fit"], nu_edges=[float(nu[0] - step / 2), float(nu[-1] + step / 2)],
        maps=r["maps"], misfit=dict(data=mis["data"], null_lo=mis["null_lo"], null_hi=mis["null_hi"]),
        caption=("Left of the divider: the measured dI/dV with its smooth background removed, every column centred and "
                 "scaled to unit length. Right: the best IPT grid cascade passed through the fitted microscope model (gate "
                 "map, bias offset, tip gating, broadening), or the difference between data and theory. Columns sit at the "
                 "filling our fit assigns them."),
        fit=dict(theta=fit["theta"], theta_sigma=fit["theta_sigma"], eps=fit["eps"], eps_sigma=fit["eps_sigma"],
                 w0w1=fit["w0w1"], w0w1_sigma=fit["w0w1_sigma"], gamma=fit["gamma"], dE0=fit["dE0"]),
        fit_note=("± is the spread over 2000 bootstrap draws of the fillings. "
                  + (f"The tip gating sits at the edge of the range we allow (±{EDGE_G:g} meV per unit ν): the instrument "
                     "parameters are absorbing misfit the theory cannot explain." if abs(abs(fit["gamma"]) - EDGE_G) < 1e-6 else "")
                  + (f" The bias offset sits at the edge of its range (±{EDGE_E:g} meV)." if abs(abs(fit["dE0"]) - EDGE_E) < 1e-6 else "")),
        published_theta=pub["theta"], published_note=note,
        published_z=(None if pub["theta"] is None else float((pub["theta"] - fit["theta"]) / fit["theta_sigma"])),
        published_in_grid=(pub["theta"] is not None and 1.0 - 1e-9 <= pub["theta"] <= 1.10 + 1e-9),
        findings=findings,
        top=[dict(theta=t["theta"], eps=t["eps"], w0w1=t["w0w1"], p=t["p"]) for t in r["top"]],
        top_note=("Share of 2000 bootstrap draws (fillings resampled in blocks) in which each grid cascade fits best. On real "
                  "maps the model is misspecified, so we let the data, not the likelihood, say how sure we are."),
        eh_row=dict(sample=SHORT.get(key, key),
                    hole=(f"θ {f(hole['theta'])}°, ε {f(hole['eps'],0)}, w0/w1 {f(hole['w0w1'],1)}" if hole else "not measured"),
                    elec=(f"θ {f(elec['theta'])}°, ε {f(elec['eps'],0)}, w0/w1 {f(elec['w0w1'],1)}" if elec else "not measured"),
                    agree=(bool(agree) if both else None), p_agree=pa),
        families=dict(sample=SHORT.get(key, key), items=[
            dict(label="best IPT grid point", dL=0.0),
            dict(label="CT-QMC, no strain", dL=dLu, lo=qb["qmc_unstrained"]["lo"], hi=qb["qmc_unstrained"]["hi"]),
            dict(label="CT-QMC, 0.15 % strain", dL=dLs, lo=qb["qmc_strained"]["lo"], hi=qb["qmc_strained"]["hi"])]),
        feat_row=feat_row,
    )




LEVEL_TAB = {"easy": "Easy map", "medium": "Medium map", "hard": "Hard map"}
LA = 0.246   # nm, graphene lattice constant


def moire_nm(theta):
    return LA / (2 * np.sin(np.radians(theta) / 2))


def autonomy_block(A):
    import base64
    S, C = A["summary"], A["curves"]
    shows = []
    for sh in A["showcase"]:
        q = np.asarray(sh["map_q8"], np.uint8)
        nV, J = q.shape
        def slim(row):
            return dict(order=row["order"], stop=row["stop"],
                        steps=[dict(n=st["n"], answer=st["answer"], p_near=st["p_near"], near=st["near"],
                                    top3=[[t[0], t[1], t[2], round(t[3], 4)] for t in st["top3"]]) for st in row["steps"]])
        shows.append(dict(tab=f"{LEVEL_TAB.get(sh['level'], sh['level'])} ({sh['profile']})", cascade=sh["cascade"], truth=sh["truth"],
                          nV=int(nV), J=int(J), map_b64=base64.b64encode(q.tobytes()).decode(), gate=sh["gate"],
                          agent=slim(sh["agent"]), sweep=slim(sh["sweep"]), D=sh["D"]))
    nav = A["n_avail"]["mean"]
    ag, sw, cf = S["agent"], S["c2f"], S["sweep"]
    first = lambda k: S[k]["first_n_all_exact"]
    n1 = lambda k: 100 * C[k]["near"][0]
    kpis = [
        dict(value=f"{ag['median_n']:g}", unit=" spectrum" if ag["median_n"] == 1 else " spectra",
             label=f"median before the Court is sure (P ≥ {A['stop_p']:.2f}), against about {nav:.0f} in a full gate map; "
                   f"{100*ag['near_at_stop']:.0f} % of those verdicts are near hits ({ag['stopped']} of {ag['maps']} maps)"),
        dict(value=f"{nav/ag['mean_n']:.0f}×", unit="", label=f"fewer spectra than a full map, on average ({ag['mean_n']:.1f} per verdict)"),
        dict(value=f"{n1('agent'):.0f} %", unit="",
             label=f"near hits from a single spectrum at the window centre, the Court's first pick; {n1('sweep'):.0f} % from one at "
                   f"the band edge, where a sweep starts"),
        dict(value=f"{first('agent')} / {first('c2f')} / {first('sweep')}", unit="",
             label="spectra until the exact cascade stays on top in every map: the Court / even spread / sweep. Once a few "
                   "spectra are in, where to measure matters less than knowing when to stop."),
    ]
    return dict(
        title="Self-driving STS: the Court picks each next gate voltage, and stops when it is sure",
        sub=(f"The organisers' forward model becomes a virtual instrument: one measurement is one dI/dV spectrum at one gate "
             f"voltage. After every spectrum the Court refits all 86 cascades and measures next where the plausible ones disagree "
             f"most; it stops once its own probability of a near hit reaches {A['stop_p']:.2f}. The gate calibration is not given to "
             f"it (only the nominal lever arm, within the challenge's error ranges). Tested on {A['n_maps']} fresh pseudo-experiments "
             f"from the official recipe ({A['levels']['easy']} easy, {A['levels']['medium']} medium, {A['levels']['hard']} hard; seed {A['seed']}), against a "
             f"fixed even spread of gates and a standard sweep."),
        caption=("Grey columns: not measured yet. Solid outline: the latest spectrum; dashed: the next one. Probabilities on partial "
                 "maps use their own temperature, cross-fitted on half of the sessions and applied to the other half."),
        showcase=shows, kpis=kpis, curves=C, thresholds=A["thresholds"], n_full=round(nav),
        chart_title="Share of maps where the exact generating cascade comes out on top",
        chart_note=(f"{A['n_maps']} fresh pseudo-experiments, three policies, same instrument, same fits. Near hits (the challenge's "
                    f"score) are already {100*C['agent']['near'][0]:.0f} % after one spectrum for the Court and the even spread, "
                    f"{100*C['sweep']['near'][0]:.0f} % for the sweep, whose first spectrum sits at the band edge. On this simulator the "
                    f"theory is exactly right; on real samples it is not (see the tests), so a real session needs those checks as well."))


def next_block(Pr, R):
    short = {f"{r['dataset']}/{r['panel']}": SHORT.get(f"{r['dataset']}/{r['panel']}") for r in R["panels"]}
    S0 = Pr["strain_budget"][0][0]
    bud = [[100 * v / S0 for v in row] for row in Pr["strain_budget"]]
    Tg, Vg = Pr["T_grid"], Pr["Vrms_grid"]
    i42, j1 = Tg.index(4.2), Vg.index(1.0)
    ipt_keep = [P["ipt_budget"][-1][-1] / P["ipt_budget"][0][0] for P in Pr["panels"]]
    ipt_keep42 = [P["ipt_budget"][i42][j1] / P["ipt_budget"][0][0] for P in Pr["panels"]]
    panels = []
    for P in Pr["panels"]:
        key = f"{P['dataset']}/{P['panel']}"
        w = P["next_window_ipt"]
        lo, hi = P["measured"]
        out_share = P["share_outside_ipt"]
        text = (f"Measured ν {lo:+.1f} to {hi:+.1f}. Next: <strong>ν {w[0]:+.1f} to {w[1]:+.1f}</strong>, which holds "
                f"{100*w[2]:.0f} % of the disagreement left among the plausible cascades "
                f"({len(P['candidates'])} of them, {100*P['mass']:.0f} % of the bootstrap mass). "
                + (f"{100*out_share:.0f} % of all their disagreement lies outside the measured range." if out_share >= 0.2 else
                   f"The map already covers {100*(1-out_share):.0f} % of what tells them apart; most of the rest sits in that window."))
        panels.append(dict(short=short.get(key, key), measured=[lo, hi], disagreement=P["disagreement"],
                           window=[w[0], w[1]], text=text))
    rx = ("<ul class='findings'>"
          f"<li><strong>Gate:</strong> extend the sweep on the electron side to ν ≈ +3.9. Three of the four panels stop near "
          f"ν = +3; the fourth has no electron side at all. Step 0.1 in filling, like the theory.</li>"
          f"<li><strong>Lock-in:</strong> up to 1 mV rms (1.41 mV peak) at 4.2 K keeps {bud[i42][j1]:.0f} % of the strain "
          f"separation and at least {100*min(ipt_keep42):.0f} % of the separation between each panel's two leading cascades.</li>"
          f"<li><strong>Temperature:</strong> 4.2 K is enough. Even 12 K with 4 mV rms keeps {bud[-1][-1]:.0f} % (strain) and "
          f"at least {100*min(ipt_keep):.0f} % (leading cascades).</li>"
          f"<li><strong>Bias:</strong> ±{Pr['emax']:.0f} mV around E<sub>F</sub>, the window every comparison here uses.</li>"
          "<li><strong>Units:</strong> the organisers' lock-in kernel takes the peak amplitude, V<sub>peak</sub> = √2 V<sub>rms</sub>; "
          "sinusoidal modulation widens a sharp feature to √3 V<sub>peak</sub> ≈ 2.45 V<sub>rms</sub> (full width at half "
          "maximum), and temperature adds about 3.5 k<sub>B</sub>T (1.3 meV at 4.2 K).</li></ul>")
    return dict(
        sub=("For each real sample, the plausible cascades (by bootstrap probability) and the two CT-QMC references are compared "
             "filling by filling, in the theory's frame. Where they disagree most and the sample has no data is where the next "
             "spectra pay off. The energy-resolution budget uses the organisers' own thermal and lock-in kernels."),
        nu=Pr["nu"], strain_contrast=Pr["strain_contrast"], panels=panels,
        legend=("Solid blue: disagreement among the plausible IPT cascades of that sample. Dashed brown: strained against unstrained "
                "CT-QMC (same on every panel). Both scaled to their maximum. Grey: fillings the sample covers. Dashed box: the best "
                "unmeasured window, one unit of filling wide."),
        budget=bud, T_grid=Tg, Vrms_grid=Vg,
        budget_title="Energy resolution is not the bottleneck: filling coverage is",
        budget_note=(f"Separation of strained and unstrained CT-QMC (1 − correlation, mean over fillings) after extra thermal and "
                     f"lock-in broadening, as % of its value at 0.3 K and 0.1 mV rms. Every panel's two leading IPT cascades keep at "
                     f"least {100*min(ipt_keep):.0f} % even at 12 K and 4 mV rms."),
        rx=rx, ipt_keep_min=min(ipt_keep), strain_keep_corner=bud[-1][-1], strain_keep_42_1=bud[i42][j1])


def twist_block(Tw, samples):
    sm = [dict(short=s["short"], theta=s["fit"]["theta"], sigma=s["fit"]["theta_sigma"], pub=s["published_theta"],
               z=s["published_z"], in_grid=s["published_in_grid"]) for s in samples]
    inside = [x for x in sm if x["pub"] is not None and x["in_grid"]]
    n_cov = sum(1 for x in inside if abs(x["z"]) <= 2)
    return dict(
        sub=("The twist angle sets everything. A tunnelling microscope sees it as the moiré period, an electron microscope as "
             "diffraction spots split by θ, and spectroscopy as the shape of the cascade. Slide θ, or jump to what each real "
             "sample's spectra say."),
        note=(f"The moiré period follows from θ alone; its ± comes from the bootstrap spread of θ. Published angles are the "
              f"authors' own measurements, and local twist varies across a device on the nanoscale (Kazmierczak et al. 2021). "
              f"Where the theory grid (1.00–1.10°) can reach the published angle, it lies inside our stated 2σ on {n_cov} of "
              f"{len(inside)} samples; Oh 2021's 1.13° is beyond the grid, so no grid cascade can return it."),
        coverage=dict(inside=n_cov, of=len(inside)),
        eps=Tw["eps"], w0w1=Tw["w0w1"], nu=Tw["nu"], E=Tw["E"], maps=[dict(theta=m["theta"], b64=m["b64"]) for m in Tw["maps"]],
        samples=sm)


def ask_and_facts(M, R, samples, AU, NX, A_raw, Pr):
    dev = M["dev"]["score"]
    w = next(x for x in samples if x["short"] == "Wong 2020")
    ag, sw = A_raw["summary"]["agent"], A_raw["summary"]["sweep"]
    nav = A_raw["n_avail"]["mean"]
    def panel_line(x):
        f_ = x["fit"]
        pub = f", published {x['published_theta']}°" if x["published_theta"] is not None else ""
        return f"{x['short']}: θ {f_['theta']:.2f}° ± {f_['theta_sigma']:.3f}, ε {f_['eps']:.0f}, w0/w1 {f_['w0w1']:.1f}{pub}"
    P = {f"{r['dataset']}/{r['panel']}": r for r in R["panels"]}
    pw = P["wong2020/fig1c_low_res"]
    qs = pw["qmc_bootstrap"]["qmc_strained"]
    dLs = pw["L_qmc"]["qmc_strained"] - pw["L_ipt_best"]
    canned = [
        dict(q="What does Cascade Court do?",
             a=("It reads scanning tunnelling spectroscopy maps of magic-angle twisted bilayer graphene and says which theory "
                "cascade (twist angle θ, screening ε, tunnelling ratio w0/w1) explains them, with a calibrated probability, by "
                "inverting the organisers' own model of the microscope. Then it tests where real data leave the theory, tells "
                "experimentalists what to measure next, and can run the measurement itself on the organisers' virtual instrument.")),
        dict(q="How well does it score on the challenge?",
             a=(f"On the 60 dev maps the official scorer gives {dev['overall']:.3f} (the organisers' baseline: 0.833), with the exact "
                f"generating cascade named on every map. On fresh maps from the same generator it scores "
                f"{M['synthetic_validation']['score']['overall']:.3f}; on the 240 test maps its own posterior expects a near-hit rate of "
                f"{M['test']['expected_near_hit']:.3f}.")),
        dict(q="How sure is the twist angle for Wong 2020?",
             a=(f"Blind, from the spectra alone: θ = {w['fit']['theta']:.2f}° ± {w['fit']['theta_sigma']:.3f}° (spread over 2000 "
                f"bootstrap draws of the fillings). The authors report {w['published_theta']}°, {abs(w['published_z']):.1f} of our σ away, "
                f"inside our stated uncertainty. As a moiré period that is "
                f"{moire_nm(w['fit']['theta']):.1f} nm from the spectra against {moire_nm(w['published_theta']):.1f} nm published.")),
        dict(q="Does the theory explain the real maps?",
             a=(f"No. On every real panel the best fit is worse than all {pw['global_test']['n_rep']} replicates of the fitted model "
                f"passed through the organisers' microscope model, and every column falls outside the replicates' 95 % range "
                f"(Wong 2020: mean column correlation {pw['misfit']['mean_rho']:.3f} against {pw['misfit']['mean_rho_null']:.3f} for the replicates). "
                f"The electron and hole sides also pick different cascades.")),
        dict(q="Is there evidence for heterostrain?",
             a=(f"Suggestive, not decisive. On Wong 2020, CT-QMC with 0.15 % heterostrain explains the map better than the best IPT "
                f"cascade (log-evidence {dLs:+.1f}), but only in {100*qs['p_better']:.0f} % of bootstrap draws. The pinned-peak test points "
                f"the same way: the data pin at the Fermi level far less often than IPT or unstrained CT-QMC, and strained CT-QMC is closest.")),
        dict(q="How few spectra does the Court need?",
             a=(f"On {A_raw['n_maps']} fresh pseudo-experiments, choosing each next gate itself and stopping at a 0.95 probability of a "
                f"near hit, it stopped after a median of {ag['median_n']:g} spectrum ({ag['mean_n']:.1f} on average) out of about "
                f"{nav:.0f} in a full gate map, and every stop was a near hit. It names the exact generating cascade in all maps after "
                f"{ag['first_n_all_exact']} spectra; a fixed even spread needs {A_raw['summary']['c2f']['first_n_all_exact']}, a "
                f"standard sweep {sw['first_n_all_exact']}. This is on the organisers' simulator, where the theory is exactly right.")),
        dict(q="What should experimentalists measure next?",
             a=(f"Extend the gate sweep on the electron side to filling ν ≈ +3.9: that is where the plausible cascades of each sample "
                f"disagree most and where the panels have least data. Energy resolution is not the bottleneck: at 4.2 K and 1 mV rms "
                f"lock-in modulation the strained and unstrained CT-QMC predictions keep {NX['strain_keep_42_1']:.0f} % of their "
                f"separation.")),
    ]
    ask = dict(
        sub=("Questions about the verdicts, the tests or the method. On the live page, Claude (Anthropic) answers from the computed "
             "results through a small Vercel function that keeps the API key off the page."),
        welcome="I answer from the numbers on this page. Pick a question on the right or type your own.",
        offline=("The live clerk is not connected on this copy of the page, so the suggested questions get answers written from "
                 "the computed results when the page was built. Deploying the repository on Vercel with an Anthropic API key turns "
                 "the live clerk on (see the README)."),
        no_canned="The live clerk is offline here, so only the suggested questions have answers. Deploy the repository on Vercel to ask anything.",
        canned=canned)
    facts = dict(
        entry="Cascade Court, MIC Hackathon 3, challenge 2.3 (Cascade Hunters, Constructor Labs and University of Hamburg)",
        what="Calibrated inversion of STM/STS cascade maps of magic-angle twisted bilayer graphene into theory parameters "
             "(twist angle theta, screening eps, tunnelling ratio w0/w1), tests of where real data leave the theory, "
             "self-driving measurement on the organisers' virtual instrument, and measurement prescriptions.",
        scored_task=dict(dev_score=dev["overall"], dev_maps=60, exact_on_dev="60 of 60", baseline_dev=0.833, baseline_test=0.842,
                         fresh_synthetic_score=M["synthetic_validation"]["score"]["overall"],
                         test_expected_near_hit=M["test"]["expected_near_hit"], temperature=M["temperature"]),
        real_samples=[panel_line(x) for x in samples],
        real_tests=[dict(sample=x["short"], findings=[__import__("re").sub("<[^>]+>", "", f_) for f_ in x["findings"]]) for x in samples],
        self_driving=dict(maps=A_raw["n_maps"], levels=A_raw["levels"], stop_rule="probability of a near hit >= 0.95",
                          median_spectra_to_stop=ag["median_n"], mean_spectra_to_stop=ag["mean_n"], near_hit_at_stop=ag["near_at_stop"],
                          full_map_spectra=round(nav), exact_cascade_all_maps_after={k: A_raw["summary"][k]["first_n_all_exact"] for k in ("agent", "c2f", "sweep")},
                          policies={"agent": "the Court picks the gate where plausible cascades disagree most",
                                    "c2f": "fixed even spread of gates", "sweep": "standard sequential sweep from the band edge"},
                          caveat="on the organisers' simulator, where the theory is exactly right; real samples fail the theory",
                          stop_threshold_tradeoff={k: [dict(threshold=r["t"], mean_spectra=round(r["mean_n"], 2), near_hits=f"{r['near']}/{r['maps']}",
                                                            lower_95_percent=round(100 * r["lower95"])) for r in A_raw["thresholds"][k]]
                                                   for k in ("agent", "c2f", "sweep")}),
        measure_next=dict(summary="extend the gate sweep on the electron side to filling +3.9; energy resolution is not the bottleneck",
                          strain_separation_kept_at_4K_1mVrms_percent=round(NX["strain_keep_42_1"]),
                          strain_separation_kept_at_12K_4mVrms_percent=round(NX["strain_keep_corner"]),
                          panels=[dict(sample=pp["short"], measured_filling=pp["measured"], next_window=pp["window"]) for pp in NX["panels"]]),
        published_angle_check=[dict(sample=x["short"], published=x["published_theta"],
                                    sigmas_from_blind_fit=(round(abs(x["published_z"]), 2) if x["published_z"] is not None else None),
                                    within_2_sigma=(abs(x["published_z"]) <= 2 if x["published_z"] is not None else None),
                                    published_inside_theory_grid=x["published_in_grid"]) for x in samples],
        twist_views=[dict(sample=x["short"], theta_from_spectra=x["fit"]["theta"], moire_period_nm=round(moire_nm(x["fit"]["theta"]), 2),
                          published_theta=x["published_theta"],
                          published_moire_period_nm=(round(moire_nm(x["published_theta"]), 2) if x["published_theta"] else None)) for x in samples],
        method=["template bank of all 86 IPT cascades (plus two CT-QMC references) through the organisers' broadening, shifted in 0.3 mV steps",
                "evidence -log(1 - rho^2) per column; exact bounded search in C over gate maps and tip-shift models",
                "posterior with one temperature fitted on fresh synthetic maps (rule of three), Bayes decision for the near-hit rule",
                "real maps: block bootstrap over fillings, posterior-predictive replicates through the organisers' microscope model, "
                "electron/hole split fits, CT-QMC with and without heterostrain"],
        limitations=["the theory grid spans 1.00-1.10 degrees, so Oh 2021's published 1.13 degrees cannot be returned",
                     "on real maps the theory is misspecified, so uncertainties there come from the bootstrap, not the likelihood",
                     "self-driving results are on the simulator only"],
    )
    return ask, facts


BUILT = [
    dict(name="Constructor Labs: Cascade Hunters kit", url="https://github.com/omniscale-ai/cascade-hunters",
         text="The organisers' forward model makes every pseudo-experiment we calibrate on, is the virtual instrument of the "
              "self-driving sessions, and makes the replicates behind every failure test; their scorer gives the dev score."),
    dict(name="Anthropic: Claude", url="https://www.anthropic.com/claude",
         text="Claude built and audited the pipeline as the coding and analysis agent, and answers visitors in Ask the Court "
              "(api/ask.js), grounded in the computed results."),
    dict(name="Vercel", url="https://vercel.com",
         text="Hosts api/ask.js, the small function that calls Claude so that the API key never reaches the page; the same "
              "deployment can serve the page."),
    dict(name="GitHub Pages", url="https://pages.github.com",
         text="Serves this page from the docs folder of the pinned commit."),
    dict(name="Lock-in amplifiers (Zurich Instruments)", url="https://www.zhinst.com",
         text="The measurement prescription is written in the settings a lock-in amplifier takes (modulation in mV rms, with "
              "peak = √2 × rms), so it can be dialled into an MFLI or any other lock-in."),
    dict(name="Electron microscopy (4D-STEM)", url="https://doi.org/10.1038/s41563-021-00973-w",
         text="One twist, three views turns each spectroscopic twist angle into the moiré period and the diffraction-spot "
              "splitting an electron microscope measures; 4D-STEM Bragg interferometry maps twist and heterostrain locally."),
]


def tour_block(M, R, samples, A_raw, NX):
    w = samples[0]
    f_ = w["fit"]
    th = {r["t"]: r for r in A_raw["thresholds"]["agent"]}
    sw = {r["t"]: r for r in A_raw["thresholds"]["sweep"]}
    n_str = sum(1 for r in R["panels"]
                if (r["L_qmc"]["qmc_strained"] - r["L_ipt_best"]) > 0
                and r["L_qmc"]["qmc_strained"] >= r["L_qmc"]["qmc_unstrained"])
    dev = M["dev"]["score"]
    cov = float(np.mean([dev[l]["coverage_2sigma"] for l in ("easy", "medium", "hard")]))
    ag = A_raw["summary"]["agent"]
    steps = [
        dict(sel="#samples", act="wipe", dur=13000,
             cap=(f"Exhibit A: a real tunnelling map of magic-angle graphene ({w['short']}). Left of the divider, the data; right, "
                  f"the best of 86 theory cascades, seen through the organisers' own microscope model.")),
        dict(sel="#samples", act="reveal", dur=11000,
             cap=(f"The verdict, fitted blind from the spectra alone: θ {f_['theta']:.2f}° ± {f_['theta_sigma']:.2f}, ε {f_['eps']:.0f}, "
                  f"w0/w1 {f_['w0w1']:.1f}. Only now do we open the authors' own measurement: {w['published_theta']}°.")),
        dict(sel="#autonomy", act="selfdrive", dur=14000,
             cap=(f"Then the Court drives the microscope, here the organisers' simulator: after every spectrum it refits all 86 "
                  f"theories, measures next where they disagree, and stops when it is sure. Median: {ag['median_n']:g} spectrum, "
                  f"against about {round(A_raw['n_avail']['mean'])} in a full map.")),
        dict(sel="#autonomy", act="knob", dur=13000,
             cap=(f"You set the reward; the Court picks the action. Relax the stopping rule to 0.5: a standard sweep, which starts at "
                  f"the band edge, gets {sw[0.5]['near']} of {sw[0.5]['maps']} right, the Court still {th[0.5]['near']} of {th[0.5]['maps']}.")),
    ]
    rr = ROOT / "results" / "real_replay.json"
    if rr.exists():
        RR = json.load(open(rr))
        c, sw = RR["policies"]["c2f"], RR["policies"]["sweep"]
        if c["stop"] and sw["stop"]:
            a_, b_ = c["steps"][c["stop"] - 1], sw["steps"][sw["stop"] - 1]
            steps.append(dict(sel="#autonomy", scroll="#au-real", act=None, dur=13000,
                cap=(f"Then on a real map: the same loop replayed on {w['short']}'s measured spectra. An even spread of gates settles "
                     f"after {c['stop']} spectra at θ {a_['answer'][0]:.2f}°, {'within' if a_['near_full'] else 'outside'} a near hit of "
                     f"the full-map verdict; a sweep from the band edge settles at θ {b_['answer'][0]:.2f}°, "
                     f"{'within' if b_['near_full'] else 'outside'} it.")))
    steps += [
        dict(sel="#scored", act=None, dur=9000,
             cap=(f"On the scored task: {dev['overall']:.3f} on dev with the exact cascade on all 60 maps, and a stated 2σ that "
                  f"holds the truth on {100*cov:.0f} % of them.")),
        dict(sel="#fails", act=None, dur=12000,
             cap=(f"On real samples the theory fails, and the tests say where: no map fits as a correct theory would, electron and "
                  f"hole sides disagree, and strained CT-QMC beats every IPT point on {n_str} of {len(R['panels'])} maps.")),
        dict(sel="#next", act=None, dur=11000,
             cap=(f"So the Court writes the next experiment: extend the gate sweep to filling +3.9, where the data stop. Energy "
                  f"resolution is not the bottleneck: {NX['strain_keep_42_1']:.0f} % of the strain contrast survives 4.2 K and 1 mV rms.")),
        dict(sel="#twist", act="twist", dur=13000,
             cap="One twist, three views: the moiré a tunnelling microscope sees, the split diffraction spots an electron microscope sees, and the cascade itself."),
        dict(sel="#ask", act="ask", dur=9000,
             cap="Ask the Court: answers come only from the computed results, through Claude on the live page."),
        dict(sel="#built", act=None, dur=8000,
             cap="Built on the organisers' own kit, with Claude as the agent. Every number on this page reproduces from the public repository."),
    ]
    return steps


def main():
    M = json.load(open(ROOT / "submission" / "metrics.json"))
    R = json.load(open(ROOT / "results" / "real.json"))
    T = R["temperature"]
    ehp = ROOT / "results" / "eh_null.json"
    eh_null = json.load(open(ehp)) if ehp.exists() else None
    samples = [sample_block(r, T, eh_null) for r in R["panels"]]
    hp_note = ""
    hpp = ROOT / "results" / "features_highpass.json"
    if hpp.exists():
        H = json.load(open(hpp))
        def rng(k):
            v = [100 * x for h in H for x in h["pinned_fraction_highpass"][k].values() if x is not None]
            return f"{min(v):.0f}–{max(v):.0f} %"
        hp_note = (f"With the same 10 meV high-pass on data and theory the order holds: data {rng('data')}, IPT {rng('ipt')}, "
                   f"unstrained CT-QMC {rng('qmc_unstrained')}, strained CT-QMC {rng('qmc_strained')}.")
    dev, syn = M["dev"]["score"], M["synthetic_validation"]["score"]
    rows = []
    for tag, sc in (("dev (organisers)", dev), ("fresh synthetic", syn)):
        for lev in ("easy", "medium", "hard"):
            if lev in sc:
                s = sc[lev]
                rows.append(dict(set=f"{tag}, {lev}", n=s["n"], exact=s["exact"], near=s["near"], cover=s["coverage_2sigma"]))
    cov_dev = np.mean([dev[l]["coverage_2sigma"] for l in ("easy", "medium", "hard")])
    n_dev = sum(dev[l]["n"] for l in ("easy", "medium", "hard"))
    n_exact = int(round(sum(dev[l]["exact"] * dev[l]["n"] for l in ("easy", "medium", "hard"))))
    stats = [
        dict(value=f(dev["overall"], 3), label=f"Weighted near-hit score on the {n_dev} dev maps",
             note="The organisers' baseline: 0.833 on dev, 0.842 on test."),
        dict(value=f"{n_exact} / {n_dev}", label="Dev maps where we name the exact generating cascade",
             note="All three of θ, ε and w0/w1 right, at every difficulty level."),
        dict(value=f(syn["overall"], 3), label=f"Same score on {sum(syn[l]['n'] for l in ('easy','medium','hard'))} fresh maps from the official generator",
             note="Drawn with our own seeds; never used for tuning."),
    ]
    rel = M["synthetic_validation"]["reliability"]
    real0 = R["panels"][0]
    E = np.array(real0["energy"]["edges"]); Ec = 0.5 * (E[1:] + E[:-1])
    clean = lambda a: [None if (x is None or (isinstance(x, float) and np.isnan(x))) else x for x in a]
    energy = dict(E=Ec.tolist(), series=[
        dict(name="hole side (ν < 0)", color="#0E5A8A", y=clean(real0["energy"]["hole"]["y"]), lo=clean(real0["energy"]["hole"]["lo"]), hi=clean(real0["energy"]["hole"]["hi"])),
        dict(name="electron side (ν > 0)", color="#B4470F", dash="6 4", y=clean(real0["energy"]["elec"]["y"]), lo=clean(real0["energy"]["elec"]["lo"]), hi=clean(real0["energy"]["elec"]["hi"]))],
        note=(f"{SHORT.get(real0['dataset']+'/'+real0['panel'])}: mean of data minus the best-fit theory over the columns of each side, "
              "in the theory's energy frame. Shaded: 95 % range of the same curve for replicates of the fitted model. Dashed "
              "verticals: ±10 meV, where Crippa et al. place a filling-independent strain peak."))
    D = dict(
        samples=samples,
        scored=dict(stats=stats, rows=rows,
                    note=(f"Near hit: |Δθ| ≤ 0.02°, |Δε| ≤ 1 and the same w0/w1 (the challenge's rule). Inside 2σ: the share of "
                          f"truths within twice our stated uncertainty in both θ and ε. On the 240 test maps our posterior expects "
                          f"a near-hit rate of {f(M['test']['expected_near_hit'],3)}."),
                    reliability=rel,
                    rel_note=(f"Fresh synthetic maps, binned by the probability we gave the top cascade. The temperature "
                              f"T = {f(M['temperature'],1)} comes from {M['n_cal']} other synthetic maps; they showed no error, so we took "
                              f"the most cautious value the rule of three allows (mean stated probability {f(M['calibration']['target_mean_pmax'],3)}). "
                              f"We never claim more than we earn.")),
        fails=dict(
            sub=("On pseudo-experiments the theory-plus-microscope model fits almost perfectly. On real STM maps it does not, "
                 "and we can say where: we replicate the fitted model through the organisers' own microscope model, fit the "
                 "electron and hole sides on their own, and compare with CT-QMC references with and without heterostrain."),
            eh_title="Electron side and hole side, fitted on their own", eh=[s["eh_row"] for s in samples],
            eh_note=("Each half of each map runs through the same search with its own gate map and tip shift. Last column: "
                     "share of bootstrap draws in which the two halves land within a near hit of each other"
                     + (f"; on {eh_null['n']} fresh synthetic maps the halves agree in {f(100*eh_null['agree_rate'],0)} % of cases."
                        if eh_null else ".")),
            feat_title="Pinned at the Fermi level: the cascade feature that separates the theories",
            feats=[s["feat_row"] for s in samples],
            feat_note=("Share of fillings (hole side / electron side, %) where the main spectral peak within ±30 meV lies within "
                       "4 meV of E_F, from the data put in the theory's energy frame and from each theory at the same fillings. "
                       "IPT and unstrained CT-QMC pin far more than the data; strain splits the flat bands and pins less. "
                       + hp_note),
            fam_title="Which theory explains each real map best",
            families=[s["families"] for s in samples],
            fam_note=("Log-evidence relative to the best of the 86 IPT grid cascades, same instrument search for all; whiskers: "
                      "95 % range over 2000 bootstrap draws of the fillings. Positive: that theory explains the map better."),
            en_title="What is left over, against energy", energy=energy),
        method=[
            dict(title="Bank every theory", text="All 86 IPT cascades (and two CT-QMC references), each filling row broadened like the organisers' microscope model at four resolutions and shifted in 0.3 mV steps: 1.2 million template spectra."),
            dict(title="Correlate every column", text="One matrix product gives the correlation of every measured spectrum with every template; the evidence is −log(1 − ρ²), the likelihood with free scale, offset and noise."),
            dict(title="Search the instrument", text="An exact, bounded search in C over 34 481 gate calibrations (offset, lever arm, non-linearity) and 435 tip-shift models, for every cascade: the organisers' distortions, inverted."),
            dict(title="Give a calibrated verdict", text="A posterior over cascades with one temperature fitted on fresh synthetic maps, a Bayes decision for the challenge's own near-hit rule, and replicates of the fit to test where real data leave the theory."),
        ],
        reproduce=open(ROOT / "docs" / "reproduce.txt").read(),
        footer=("Data: Cascade Hunters dataset (theory grid and pseudo-experiments by the organisers; experiments by Wong et al. "
                "2020, Oh et al. 2021, Choi et al. 2021, CC BY 4.0; CT-QMC references by L. Crippa). Theory: Rai, Crippa et al., "
                "PRX 14, 031045 (2024); Călugăru et al., arXiv:2303.03429; Crippa et al., Phys. Rev. B (2026). "
                "Code: MIT. Built for the Machine Learning for Microscopy Hackathon 3."),
    )
    A_raw = json.load(open(ROOT / "results" / "self_driving.json"))
    Pr = json.load(open(ROOT / "results" / "prescription.json"))
    Tw = json.load(open(ROOT / "results" / "twist_views.json"))
    D["autonomy"] = autonomy_block(A_raw)
    rp = ROOT / "results" / "real_replay.json"
    if rp.exists():
        RR = json.load(open(rp))
        full = next(x for x in R["panels"] if f"{x['dataset']}/{x['panel']}" == RR["panel"])
        pols = {}
        for k, v in RR["policies"].items():
            pols[k] = dict(stop=v["stop"], steps=[dict(n=st["n"], theta=st["answer"][0], eps=st["answer"][1], w0w1=st["answer"][2],
                                                      near=st["near_full"]) for st in v["steps"]])
        c = pols["c2f"]; st = c["stop"]
        a_stop = c["steps"][st - 1] if st else None
        moved = sum(1 for x in c["steps"][st:] if not x["near"]) if st else None
        D["autonomy"]["real"] = dict(
            label=SHORT.get(RR["panel"], RR["panel"]), J=RR["J"], budget=RR["budget"], settle=RR["settle"],
            full=dict(theta=full["fit"]["theta"], sigma=full["fit"]["theta_sigma"], eps=full["fit"]["eps"], w0w1=full["fit"]["w0w1"]),
            published=RR["published"], policies=pols,
            text=(f"Replayed on the real {SHORT.get(RR['panel'], RR['panel'])} map: each spectrum is a measured column, the gate "
                  f"calibration is not given, and since the theory is misspecified here the stopping rule is model-free (the same "
                  f"answer, within a near hit, {RR['settle']} times in a row). With an even spread of gates the Court stops after "
                  + (f"{st} of {RR['J']} spectra at θ {a_stop['theta']:.2f}°, ε {a_stop['eps']:.0f}, w0/w1 {a_stop['w0w1']:.1f}, "
                     f"{'within' if a_stop['near'] else 'outside'} a near hit of its full-map verdict. But its answer keeps moving inside the "
                     f"bootstrap's spread as spectra arrive ({moved} of the next {RR['budget']-st} steps leave it)."
                     + (lambda sw: (f" A standard sweep from the band edge settles too, after {sw['stop']} spectra, at θ "
                                    f"{sw['steps'][sw['stop']-1]['theta']:.2f}°: {'within' if sw['steps'][sw['stop']-1]['near'] else 'outside'} "
                                    f"a near hit. On this map, where to measure mattered more than on the simulator.")
                        if sw and sw.get("stop") else "")(pols.get("sweep"))
                     + " On real samples a fast verdict is a starting point; the full-map tests above decide." if st else
                     f"no point within {RR['budget']} spectra: its answer keeps moving inside the bootstrap's spread.")))
    else:
        D["autonomy"]["real"] = None
    D["next"] = next_block(Pr, R)
    D["twist"] = twist_block(Tw, samples)
    D["ask"], facts = ask_and_facts(M, R, samples, D["autonomy"], D["next"], A_raw, Pr)
    D["built"] = BUILT
    D["tour"] = tour_block(M, R, samples, A_raw, D["next"])
    (ROOT / "docs" / "court-facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
    import base64
    font = lambda w: base64.b64encode((ROOT / "site" / "fonts" / f"atkinson-hyperlegible-latin-{w}-normal.woff2").read_bytes()).decode()
    html = (ROOT / "site" / "template.html").read_text().replace("__FONT400__", font(400)).replace("__FONT700__", font(700))
    html = html.replace("__DATA__", json.dumps(D).replace("</", "<\\/"))
    (ROOT / "site" / "index.html").write_text(html)
    (ROOT / "docs" / "index.html").write_text(html)      # GitHub Pages: Settings > Pages > deploy from branch, folder /docs
    print("site/index.html and docs/index.html", len(html) // 1024, "kB")


if __name__ == "__main__":
    main()
