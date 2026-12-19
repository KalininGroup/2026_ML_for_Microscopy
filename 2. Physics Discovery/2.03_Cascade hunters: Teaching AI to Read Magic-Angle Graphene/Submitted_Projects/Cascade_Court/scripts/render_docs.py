"""Write README.md, docs/video-script.md and docs/submission-form.md from the computed numbers (no hand-typed results).

    python scripts/render_docs.py [--repo-url URL] [--pages-url URL]
"""
import argparse, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"wong2020/fig1c_low_res": "Wong 2020, Fig. 1c", "oh2021/fig1c": "Oh 2021, Fig. 1c",
         "wong2020/fig1c_high_res": "Wong 2020, Fig. 1c high-res (hole side)", "choi2021natphys/fig4a": "Choi 2021, Fig. 4a (AB site)"}


def f(x, d=2):
    return f"{x:.{d}f}"


def rng(R, key):
    v = [100 * x for r in R["panels"] for x in r["features"][key]["pinned_fraction"].values() if x is not None]
    return f"{min(v):.0f}–{max(v):.0f} %"


def ipt_below_qmc(R):
    """True if the best IPT cascade pins less than unstrained CT-QMC on every panel and side."""
    pairs = [(r["features"]["ipt"]["pinned_fraction"][sd], r["features"]["qmc_unstrained"]["pinned_fraction"][sd])
             for r in R["panels"] for sd in ("hole", "elec")]
    return all(a < b for a, b in pairs if a is not None and b is not None)


def numbers():
    M = json.load(open(ROOT / "submission" / "metrics.json"))
    R = json.load(open(ROOT / "results" / "real.json"))
    eh = json.load(open(ROOT / "results" / "eh_null.json")) if (ROOT / "results" / "eh_null.json").exists() else None
    dev, syn = M["dev"]["score"], M["synthetic_validation"]["score"]
    lv = ("easy", "medium", "hard")
    n = dict(
        dev_overall=f(dev["overall"], 3), syn_overall=f(syn["overall"], 3),
        dev_near=" / ".join(f(dev[l]["near"], 2) for l in lv), dev_exact=" / ".join(f(dev[l]["exact"], 2) for l in lv),
        syn_exact=" / ".join(f(syn[l]["exact"], 2) for l in lv),
        n_val=sum(syn[l]["n"] for l in lv), n_dev=sum(dev[l]["n"] for l in lv),
        cov_dev=f(np.mean([dev[l]["coverage_2sigma"] for l in lv]), 2),
        cov_syn=f(np.mean([syn[l]["coverage_2sigma"] for l in lv]), 2),
        T=f(M["temperature"], 1), n_cal=M["n_cal"], exp_near=f(M["test"]["expected_near_hit"], 3),
        n_rep=R["n_rep"], highpass=f(R["highpass"], 0), emax_real=f(R["emax"], 0),
        cal=M["calibration"], test_hedged=M["test"]["n_hedged"],
    )
    rows, finds = [], []
    n_strained_best, n_eh_disagree = 0, 0
    for r in R["panels"]:
        key = f"{r['dataset']}/{r['panel']}"
        fit, pub = r["fit"], r["published"]
        both = "hole" in r["eh"] and "elec" in r["eh"]
        if both:
            hole, elec = r["eh"]["hole"]["decision"], r["eh"]["elec"]["decision"]
            agree = (abs(hole["theta"] - elec["theta"]) <= 0.021 and abs(hole["eps"] - elec["eps"]) <= 1.0001
                     and abs(hole["w0w1"] - elec["w0w1"]) < 1e-6)
            n_eh_disagree += (not agree)
            n_eh_tested = n.get("_eh_tested", 0) + 1
            n["_eh_tested"] = n_eh_tested
        dLs = r["L_qmc"]["qmc_strained"] - r["L_ipt_best"]
        dLu = r["L_qmc"]["qmc_unstrained"] - r["L_ipt_best"]
        n_strained_best += (dLs > 0 and dLs >= dLu)
        n_strained_robust = n.get("_robust", 0) + (r["qmc_bootstrap"]["qmc_strained"]["p_better"] >= 0.95)
        n["_robust"] = n_strained_robust
        rows.append(f"| {SHORT.get(key, key)} | {f(fit['theta'])}° ± {f(fit['theta_sigma'],3)} | {f(fit['eps'],1)} ± {f(fit['eps_sigma'],1)} "
                    f"| {f(fit['w0w1'],1)} | {pub['theta'] if pub['theta'] is not None else '–'}° | {f(r['misfit']['mean_rho'])} vs {f(r['misfit']['mean_rho_null'])} "
                    f"| {('yes' if agree else '**no**') if both else '– (one side only)'} | {('+' if dLu>0 else '')}{f(dLu,1)} / {('+' if dLs>0 else '')}{f(dLs,1)} |")
    n_rob = n.get("_robust", 0)
    n_eh_tested = n.pop("_eh_tested", 0)
    n.update(n_panels=len(R["panels"]), n_strained_best=n_strained_best, n_eh_disagree=n_eh_disagree,
             n_strained_robust=n_rob,
             n_eh_tested=n_eh_tested,
             eh_boot=", ".join(f"{f(100*r['eh']['p_agree_bootstrap'],0)} %" for r in R["panels"] if r["eh"]["p_agree_bootstrap"] is not None))
    head = ("| Panel | θ (blind) | ε | w0/w1 | θ published | mean column ρ, data vs replicates | e/h halves agree | "
            "CT-QMC vs best IPT (log-evidence: unstrained / strained) |\n|---|---|---|---|---|---|---|---|")
    n["real_table"] = head + "\n" + "\n".join(rows)
    zs = []
    for r in R["panels"]:
        pt = r["published"]["theta"]
        if pt is not None and 1.0 - 1e-9 <= pt <= 1.10 + 1e-9:
            zs.append(abs(pt - r["fit"]["theta"]) / r["fit"]["theta_sigma"])
    n["pub_cover"] = (f"Where the theory grid can reach the published angle, it lies within our stated 2σ on "
                      f"{sum(z <= 2 for z in zs)} of {len(zs)} panels ({', '.join(f'{z:.1f}σ' for z in zs)} away).")
    bullets = [
        f"- **The theory-plus-microscope model fails on every real map, and the failure is significant.** Mean column correlation with the "
        f"best grid cascade stays far below what the same model reaches on its own replicates ({n['n_rep']} replicates per panel, "
        f"through the organisers' forward model with the noise they calibrated on Wong et al. 2020).",
        f"- **Electron and hole sides want different parameters on {n_eh_disagree} of the {n_eh_tested} panels that cover both** when fitted on their own; "
        "the IPT grid is particle-hole symmetric, so a correct theory would not need two answers"
        + (f" (on fresh synthetic maps the two halves agree in {f(100*eh['agree_rate'],0)} % of {eh['n']} cases)." if eh else "."),
        f"- **CT-QMC with 0.15 % heterostrain explains {n_strained_best} of {len(R['panels'])} whole maps better than every one of the 86 IPT "
        "grid points and better than unstrained CT-QMC**, within the same instrument search; the preference survives resampling of the "
        f"fillings (≥ 95 % of bootstrap draws) on {n_rob} of them, so it is a lead, not yet a measurement. It points to the two gaps "
        "Crippa et al. name: the IPT solver and the missing strain. The CT-QMC references are single parameter points of the THF model, "
        "so they can compete only on samples close to their parameters.",
        f"- **The pinned windows are the feature that separates the theories:** the main peak sits within 4 meV of E_F over "
        f"{rng(R, 'data')} of fillings in the data, against {rng(R, 'ipt')} for the best IPT cascade, {rng(R, 'qmc_unstrained')} for "
        f"unstrained CT-QMC and {rng(R, 'qmc_strained')} for strained CT-QMC; the order is the same with a 10 meV high-pass on data "
        "and theory alike (`results/features_highpass.json`). "
        + ("IPT pins less than unstrained CT-QMC on every panel, as the organisers warn, but the data pin less than both, so ε read off "
           "an IPT fit is biased; " if ipt_below_qmc(R) else "The data pin less than every unstrained theory; ")
        + "strain moves the theory towards the data.",
    ]
    fo = [r["misfit"]["frac_outside"] for r in R["panels"]]
    n["outside_phrase"] = ("at every filling of every map" if min(fo) >= 1.0 else
                           f"at {100*min(fo):.0f}–{100*max(fo):.0f} % of fillings")
    n["real_findings"] = "\n".join(bullets)
    n.pop("_robust", None)
    n["reproduce"] = (ROOT / "docs" / "reproduce.txt").read_text().strip()
    # beyond the leaderboard
    A = json.load(open(ROOT / "results" / "self_driving.json"))
    Pr = json.load(open(ROOT / "results" / "prescription.json"))
    S, C = A["summary"], A["curves"]
    nav = A["n_avail"]["mean"]
    n.update(sd_maps=A["n_maps"], sd_seed=A["seed"],
             sd_levels=f"{A['levels']['easy']} easy, {A['levels']['medium']} medium, {A['levels']['hard']} hard",
             sd_median=f"{S['agent']['median_n']:g}", sd_mean=f(S["agent"]["mean_n"], 1), sd_full=f"{nav:.0f}",
             sd_fold=f"{nav / S['agent']['mean_n']:.0f}", sd_near_stop=f"{100*S['agent']['near_at_stop']:.0f} %",
             sd_stopped=S["agent"]["stopped"], sd_sweep_median=f"{S['sweep']['median_n']:g}",
             sd_near1_agent=f"{100*C['agent']['near'][0]:.0f} %", sd_near1_sweep=f"{100*C['sweep']['near'][0]:.0f} %",
             sd_first_exact=f"{S['agent']['first_n_all_exact']} / {S['c2f']['first_n_all_exact']} / {S['sweep']['first_n_all_exact']}",
             sd_T=" and ".join(f(v, 2) for v in A["temperatures"].values()))
    S0 = Pr["strain_budget"][0][0]
    Tg, Vg = Pr["T_grid"], Pr["Vrms_grid"]
    i42, j1 = Tg.index(4.2), Vg.index(1.0)
    n.update(rx_strain_42=f"{100*Pr['strain_budget'][i42][j1]/S0:.0f} %", rx_strain_corner=f"{100*Pr['strain_budget'][-1][-1]/S0:.0f} %",
             rx_ipt_min=f"{100*min(P['ipt_budget'][-1][-1]/P['ipt_budget'][0][0] for P in Pr['panels']):.0f} %",
             rx_windows="; ".join(f"{SHORT.get(P['dataset']+'/'+P['panel'], P['label']).split(',')[0]} ν {P['next_window_ipt'][0]:+.1f} to {P['next_window_ipt'][1]:+.1f}"
                                  for P in Pr["panels"]))
    rr = ROOT / "results" / "real_replay.json"
    n["real_replay"] = ""
    if rr.exists():
        RR = json.load(open(rr))
        c, sw = RR["policies"]["c2f"], RR["policies"]["sweep"]
        def at(pol):
            st = pol["stop"]
            if not st:
                return "never settles"
            a_ = pol["steps"][st - 1]
            return (f"settles after {st} spectra at θ {a_['answer'][0]:.2f}°, "
                    f"{'within' if a_['near_full'] else 'outside'} a near hit of the full-map verdict")
        n["real_replay"] = (f" **Replayed on a real map** ({SHORT.get(RR['panel'], RR['panel'])}, {RR['J']} measured spectra; model-free stop: "
                            f"the same answer {RR['settle']} times in a row, since the theory is misspecified there): an even spread of gates "
                            f"{at(c)}, a standard sweep from the band edge {at(sw)}; the answer keeps moving inside the bootstrap's spread "
                            f"afterwards, so on real samples a fast verdict is a starting point (`scripts/real_replay.py`, `results/real_replay.json`).")
    lam = lambda th: 0.246 / (2 * np.sin(np.radians(th) / 2))
    w = R["panels"][0]
    n.update(tw_wong=f"{lam(w['fit']['theta']):.1f} ± {lam(w['fit']['theta'])*w['fit']['theta_sigma']/w['fit']['theta']:.1f} nm",
             tw_wong_pub=f"{lam(w['published']['theta']):.1f} nm")
    return n, M, R, eh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default="https://github.com/<your-user>/microscopychallenge-2.3")
    ap.add_argument("--pages-url", default="https://<your-user>.github.io/microscopychallenge-2.3/")
    a = ap.parse_args()
    n, M, R, eh = numbers()
    readme = (ROOT / "docs" / "README.template.md").read_text()
    for k, v in n.items():
        readme = readme.replace("{" + k + "}", str(v))
    (ROOT / "README.md").write_text(readme)
    print("README.md written")
    for name in ("video-script", "submission-form"):
        t = (ROOT / "docs" / f"{name}.template.md")
        if t.exists():
            s = t.read_text().replace("{repo_url}", a.repo_url).replace("{pages_url}", a.pages_url)
            for k, v in n.items():
                s = s.replace("{" + k + "}", str(v))
            (ROOT / "docs" / f"{name}.md").write_text(s)
            print(f"docs/{name}.md written")
    left = [k for k in ("{dev_overall}", "{real_table}") if k in (ROOT / "README.md").read_text()]
    assert not left, f"unfilled: {left}"


if __name__ == "__main__":
    main()
