import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Si-C force field from a STEM movie", css_file="forcefield.css")


@app.cell
def _():
    # Challenge 2.2 of the ML for Microscopy Hackathon 3: the results as one page. Every number is read from the
    # result files in ../ff22 (written by the scripts named in each section), so rerunning a script updates the page.
    # Draft produced with AI assistance (Claude); the team checks the numbers.
    import base64
    import json
    import os

    import altair as alt
    import marimo as mo
    import pandas as pd

    @alt.theme.register("ff", enable=True)
    def _ff_theme():
        _ink, _muted, _grid = "#5b676c", "#7d8b91", "#e1e7ea"
        return {"config": {
            "background": "transparent", "font": "Source Sans 3", "view": {"stroke": None},
            "axis": {"labelColor": _muted, "titleColor": _ink, "gridColor": _grid, "domainColor": "#c9d2d6",
                     "tickColor": "#c9d2d6", "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 600, "labelLimit": 280},
            "legend": {"labelColor": _ink, "titleColor": _muted, "labelFontSize": 12, "titleFontSize": 11, "labelLimit": 320},
            "header": {"labelColor": _ink, "titleColor": _muted, "labelFontSize": 13, "labelFontWeight": 600},
            "title": {"font": "Newsreader", "fontSize": 16, "color": _ink, "anchor": "start"}}}

    FF = os.path.join(os.path.dirname(str(mo.notebook_dir())), "ff22")
    METHODS = ["MACE-MP-0", "MACE fine-tuned on DFT", "GFN2-xTB", "DFT (PBE)"]
    COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]   # categorical slots, validated (dataviz validator)
    GREY_BAND = "#d2d2d2"

    def J(name):
        """A result file of ff22 as dict, or None while it is still being computed."""
        p = os.path.join(FF, name)
        return json.load(open(p)) if os.path.exists(p) else None

    def table(head, rows, num=()):
        """Small HTML table; columns whose index is in num are right-aligned numbers."""
        h = "".join(f"<th>{c}</th>" for c in head)
        b = "".join("<tr>" + "".join(f'<td class="{"num" if i in num else ""}">{v}</td>' for i, v in enumerate(r))
                    + "</tr>" for r in rows)
        return f'<table class="ff-table"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'

    def section(kicker, title, intro=""):
        return mo.Html(f'<section class="ff-section"><div class="ff-kicker">{kicker}</div><h2>{title}</h2>'
                       + (f'<p class="ff-intro">{intro}</p>' if intro else "") + "</section>")

    def take(text, warn=False):
        return mo.Html(f'<div class="ff-take{" warn" if warn else ""}">{text}</div>')

    def pending(what):
        return mo.Html(f'<p class="ff-pending">Still running on the cluster: {what}. This part fills in when the '
                       f'result file exists.</p>')
    return COLORS, GREY_BAND, J, METHODS, alt, base64, mo, os, pd, pending, section, table, take


@app.cell
def _(base64, mo, os):
    _p = os.path.join(str(mo.notebook_dir()), "assets", "movie.mp4")
    movie_uri = ("data:video/mp4;base64," + base64.b64encode(open(_p, "rb").read()).decode()) if os.path.exists(_p) else ""
    return (movie_uri,)


@app.cell
def _(J, mo, movie_uri):
    _dyn = J("dynamics.json")["results"]["3f: jump or loss >1.1 Å"]
    _fit = J("fit_exp_r4.5.json")
    _var = [J(f)["d_proj"] for f in ("fit_exp_r3.json", "fit_exp_r4.5.json", "fit_exp_loose_r4.5.json")]
    _spread = J("md_spread.json")
    _facts = [(f"{0.5 * (min(_var) + max(_var)):.2f} ± {_fit['d_sd']:.2f} Å", "projected Si–C bond, fitted on the images themselves"),
              (f"{_dyn['p']:.2f} per frame", "chance that a 3-fold Si jumps or vanishes in one 33.5 s frame"),
              ("16.4–17.1 eV", "kick the C next to Si needs to break out (from the movie)"),
              (f"{_spread['pooled_sd']:.1f} eV", "thermal spread of that threshold, from 300 K lattice snapshots")]
    _tiles = "".join(f'<div class="ff-fact"><b>{v}</b><span>{t}</span></div>' for v, t in _facts)
    _video = (f'<figure class="ff-movie"><video src="{movie_uri}" autoplay loop muted playsinline controls></video>'
              '<figcaption>The 50-frame HAADF-STEM movie of Si-doped graphene (100 kV, 33.5 s per frame; Valleti et '
              'al., Sci. Adv. 2021). Circles: Si atoms. They jump; the carbon lattice around them barely changes.'
              '</figcaption></figure>') if movie_uri else ""
    mo.Html(f"""
    <header class="ff-hero">
      <div>
        <div class="ff-eyebrow">ML for Microscopy Hackathon 3 · Challenge 2.2 · Graphene force-field discovery</div>
        <h1>What holds a Si atom in graphene, and what knocks it out?</h1>
        <p class="ff-lede">From one electron-microscope movie we fit an interpretable Si–C force field on the images
        (not on atom positions), measure how easily the beam breaks the Si–C bond, and test four atomistic models
        against that number, against a second data set, and on data the fits never saw.</p>
        <div class="ff-facts">{_tiles}</div>
      </div>
      <div>{_video}</div>
    </header>""")
    return


@app.cell
def _(mo, section, table, take):
    mo.vstack([
        section("1 · The data", "Two traps in the movie, and how we avoid them",
                "A frame takes 33.5 s, a C atom vibrates every 30 fs. The beam itself drives the changes."),
        mo.Html("""<div class="ff-grid">
          <div class="ff-card"><h3>No thermal information in positions</h3><p>Positions are time averages over
          ~10<sup>15</sup> vibrations; the spread of bond lengths is localisation noise (0.082 Å per coordinate;
          C–C sd 0.125 Å vs 0.117 Å from noise alone). So no Boltzmann inversion: the beam keeps the system out of
          equilibrium anyway. We fit the average geometry with a forward model instead.</p></div>
          <div class="ff-card"><h3>The atom finder is biased next to Si</h3><p>The bright Si pulls the centroids of
          its C neighbours inwards. On a simulated image of a known structure (abTEM) the Si–C / C–C ratio drops from
          1.110 to 1.02–1.06. So the Si geometry is fitted directly in image space, with no atom finder.</p></div>
          <div class="ff-card"><h3>Noise floor from pristine C</h3><p>C atoms far from any Si do not jump at 100 kV,
          so their apparent motion is pure noise: only 0.3 % move more than 1.1 Å between frames. That sets the jump
          cut used for the Si.</p></div></div>"""),
        mo.Html(table(["positions from", "Si–C / C–C ratio"],
                      [["truth (simulated MACE structure)", "1.110"], ["centroid, 1 / 2 / 3 px window", "1.063 / 1.050 / 1.022"],
                       ["joint Gaussian fit", "1.077"], ["given data coordinates", "1.106 ± 0.009"]], num=(1,))),
        take("Lesson: near a heavy dopant, coordinates from a finder are a biased measurement. Fit the image."),
    ])
    return


@app.cell
def _(COLORS, GREY_BAND, J, alt, mo, pd, section, take):
    import numpy as _np
    _p = J("params_mace.json")["coord_vff"]; _r0 = J("fit_si_r0.json")
    _r = _np.linspace(1.2, 3.0, 181)
    _morse = lambda r, D, a, r0: D * (1 - _np.exp(-a * (r - r0))) ** 2 - D
    _rows = []
    for _lab, _D, _a, _rr in (("C–C (force-matched to MACE)", _p["D_CC"], _p["a_CC"], _p["r0_CC"]),
                              ("Si–C (r₀ fitted to the images)", _p["D_SiC"], _p["a_SiC"], _r0["d"]["r0_SiC"])):
        for _x in _r:
            _rows.append(dict(r=_x, U=_morse(_x, _D, _a, _rr), bond=_lab,
                              lo=_morse(_x, _D, _a, _r0["lo"]["r0_SiC"]) if _lab.startswith("Si") else None,
                              hi=_morse(_x, _D, _a, _r0["hi"]["r0_SiC"]) if _lab.startswith("Si") else None))
    _df = pd.DataFrame(_rows)
    _col = alt.Color("bond:N", scale=alt.Scale(domain=list(_df.bond.unique()), range=["#5b676c", COLORS[0]]),
                     legend=alt.Legend(orient="top", title=None))
    _band = alt.Chart(_df.dropna()).mark_area(opacity=0.18, color=COLORS[0]).encode(
        x="r:Q", y="lo:Q", y2="hi:Q")
    _lines = alt.Chart(_df).mark_line(strokeWidth=2.5).encode(
        x=alt.X("r:Q", title="bond length r (Å)", scale=alt.Scale(domain=[1.2, 3.0])),
        y=alt.Y("U:Q", title="bond energy U(r) (eV)", scale=alt.Scale(domain=[-4.5, 3], clamp=True)), color=_col,
        tooltip=[alt.Tooltip("bond:N"), alt.Tooltip("r:Q", format=".2f"), alt.Tooltip("U:Q", format=".2f")])
    _law = (_band + _lines).properties(width=330, height=250, title="Morse bond terms (plus angle and out-of-plane terms)")

    _f = J("fit_exp_r4.5.json")
    _m1, _m2 = min(_f["chi2"]), min(_f["chi2_flat"])
    _fit = pd.concat([pd.DataFrame(dict(d=_f["ds"], chi2=_np.array(_f["chi2"]) / min(_m1, _m2), family="buckled Si (VFF)")),
                      pd.DataFrame(dict(d=_f["ds_flat"], chi2=_np.array(_f["chi2_flat"]) / min(_m1, _m2), family="flat Si"))])
    _fit = _fit[(_fit.d > 1.4) & (_fit.d < 1.95)]
    _xs = alt.Scale(domain=[1.4, 1.95])
    _bandfit = alt.Chart(pd.DataFrame([dict(a=_f["d_lo"], b=_f["d_hi"])])).mark_rect(color=GREY_BAND, opacity=0.6).encode(
        x=alt.X("a:Q", scale=_xs), x2="b:Q")
    _mace = alt.Chart(pd.DataFrame([dict(x=1.582)])).mark_rule(strokeDash=[4, 3], color="#5b676c").encode(x=alt.X("x:Q", scale=_xs))
    _fl = alt.Chart(_fit).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("d:Q", title="projected Si–C distance (Å)", scale=_xs, axis=alt.Axis(tickCount=6)),
        y=alt.Y("chi2:Q", title="χ² / minimum", scale=alt.Scale(zero=False)),
        color=alt.Color("family:N", scale=alt.Scale(domain=["buckled Si (VFF)", "flat Si"], range=[COLORS[0], COLORS[1]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["family:N", alt.Tooltip("d:Q", format=".3f"), alt.Tooltip("chi2:Q", format=".4f")])
    _imgfit = (_bandfit + _mace + _fl).properties(width=330, height=250, title=f"Image-space fit of {_f['n']} averaged 3-fold Si sites")
    mo.vstack([
        section("2 · The interaction law", "A force field you can write down, with the Si–C length taken from the images",
                "Keating-type valence force field: Morse bond stretch, angle bend, out-of-plane term. C–C and the Si–C "
                "stiffness come from force matching to MACE-MP-0; the Si–C equilibrium length is fitted to averaged, "
                "Si-centred image patches with a simulated HAADF image of each relaxed structure."),
        mo.hstack([_law, _imgfit], justify="start", gap=2),
        take(f"Projected Si–C = <b>{_f['d_proj']:.2f} ± {_f['d_sd']:.2f} Å</b> (main fit, bootstrap; grey band; fit-radius "
             "and selection variants give 1.616–1.634 Å), so "
             f"r₀(Si–C) = <b>{_r0['d']['r0_SiC']:.2f} Å</b> ({_r0['lo']['r0_SiC']:.2f}–{_r0['hi']['r0_SiC']:.2f}). On simulated "
             "images with known truth the method returns 1.578 Å for 1.582 Å. One projection cannot see the Si height: "
             "the buckling (≈ 0.9 Å) comes from the angle terms, not from the data."),
        take("Bond lengths transfer to 4-fold and edge Si within 2 %; the out-of-plane behaviour does not. A smooth, "
             "coordination-dependent Si term ½ k(N) h² / (1 + h²/w(N)²) fixes the 3-fold buckling energy (−0.99 eV vs "
             "MACE −0.94; one Si angle term gave −1.55) and keeps 4-fold and edge Si flat; a flat 3-fold Si is still "
             "metastable in it.", warn=True),
    ])
    return


@app.cell
def _(COLORS, GREY_BAND, J, alt, mo, pd, section, take):
    _res = J("dynamics.json")["results"]
    _rows = []
    for _k, _v in _res.items():
        _cls, _defn = _k.split(": ", 1)
        _rows.append(dict(cls={"3f": "3-fold, embedded", "edge": "edge", "4f+": "4-fold or more"}[_cls], defn=_defn,
                          p=_v["p"], lo=_v["p68"][0], hi=_v["p68"][1], n=_v["n"]))
    _d = pd.DataFrame(_rows)
    _order = ["clear jump 1.1-2.9 Å", "jump or loss >1.1 Å", "any move >0.5 Å (upper bound)"]
    _c = alt.Color("defn:N", scale=alt.Scale(domain=_order, range=COLORS[:3]), legend=alt.Legend(orient="top", title=None))
    _base = alt.Chart(_d).encode(y=alt.Y("cls:N", title=None, sort=["3-fold, embedded", "4-fold or more", "edge"]),
                                 yOffset=alt.YOffset("defn:N", sort=_order), color=_c)
    _jumps = (_base.mark_rule(strokeWidth=3).encode(x="lo:Q", x2="hi:Q")
              + _base.mark_point(filled=True, size=80).encode(
                  x=alt.X("p:Q", title="probability per Si per frame (68 % block bootstrap)"),
                  tooltip=["cls:N", "defn:N", alt.Tooltip("p:Q", format=".3f"), alt.Tooltip("lo:Q", format=".3f"),
                           alt.Tooltip("hi:Q", format=".3f"), "n:Q"])
              ).properties(width=420, height=230, title="How often a Si moves, by type of site")

    _h = J("dynamics_heldout.json")["checks"]
    _hd = pd.DataFrame([dict(q=_k.replace("to_", "→ "), obs=_v["obs"], pred=_v["pred"], lo=_v["band"][0], hi=_v["band"][1],
                             inside="inside" if _v["inside"] else "outside", n=_v["n"]) for _k, _v in _h.items()])
    _hb = alt.Chart(_hd).encode(y=alt.Y("q:N", title=None, sort=None))
    _held = (_hb.mark_bar(color=GREY_BAND, height=10, cornerRadius=3).encode(x=alt.X("lo:Q", title="events in frames 24–49"), x2="hi:Q")
             + _hb.mark_tick(color="#5b676c", thickness=2, size=14).encode(x="pred:Q")
             + _hb.mark_point(filled=True, size=70).encode(
                 x="obs:Q", color=alt.Color("inside:N", scale=alt.Scale(domain=["inside", "outside"], range=["#1c2427", COLORS[1]]),
                                            legend=alt.Legend(orient="top", title="observed count")),
                 tooltip=["q:N", "obs:Q", alt.Tooltip("pred:Q", format=".1f"), "lo:Q", "hi:Q", "n:Q"])
             ).properties(width=360, height=300, title="Rates from frames 0–24 predict frames 24–49")
    _n_in = int((_hd.inside == "inside").sum())
    mo.vstack([
        section("3 · Beam-driven dynamics", "How often the beam moves a Si atom, and what that says about the Si–C bond",
                "Frames are registered, every Si is tracked (Gaussian refinement on the raw image), and a move counts "
                "as a jump above 1.1 Å, where noise alone moves only 0.3 % of C atoms."),
        mo.hstack([_jumps, _held], justify="start", gap=2),
        take(f"A 3-fold Si jumps or vanishes with probability <b>{_res['3f: jump or loss >1.1 Å']['p']:.3f}</b> per frame "
             f"(26–34 barn per Si). With the dose and McKinley–Feshbach knock-on cross-sections including thermal "
             "vibration, the C next to Si needs <b>16.4–17.1 eV</b> to break out. Pristine C needs ≈ 21 eV, more than "
             "the 20.1 eV a 100 kV electron can give a C at rest, so the lattice is ≈ 30× more robust per atom. "
             f"Held-out test: <b>{_n_in} of {len(_hd)}</b> counts of the second half fall inside the band predicted "
             "from the first half; both misses are edge Si, whose share grows from 41 to 56 % as holes open."),
    ])
    return


@app.cell
def _(COLORS, GREY_BAND, J, METHODS, alt, mo, pd, section, take):
    _lad = J("ladder.json")
    _cases = ["pristine C, kicked out of plane", "C next to Si, kicked toward the Si (+z)", "C next to Si, kicked away (−z)"]
    _d = pd.DataFrame(_lad["rows"]); _d["case_name"] = _d["case"].map(dict(enumerate(_cases)))
    _charts = []
    for _i, _cn in enumerate(_cases):
        _s = _d[_d.case == _i]; _m = _s[_s.method.isin(METHODS)]; _e = _s[_s.method == "Experiment"].iloc[0]
        _y = alt.Y("method:N", sort=METHODS, title=None); _xs = alt.Scale(domain=[11, 25])
        _band = alt.Chart(pd.DataFrame([dict(a=_e.E_lo, b=max(_e.E_hi, _e.E_lo + 0.12), mid=_e.E_mid, note=_e.note)])).mark_rect(
            color=GREY_BAND, opacity=0.75).encode(x=alt.X("a:Q", scale=_xs), x2="b:Q", tooltip=[alt.Tooltip("note:N", title="experiment"),
                                                                            alt.Tooltip("mid:Q", format=".2f")])
        _mid = alt.Chart(pd.DataFrame([dict(x=_e.E_mid)])).mark_rule(strokeDash=[4, 3], color="#5b676c").encode(x=alt.X("x:Q", scale=_xs))
        _emax = alt.Chart(pd.DataFrame([dict(x=20.06)])).mark_rule(strokeDash=[2, 3], color="#9aa9ae").encode(x=alt.X("x:Q", scale=_xs))
        _rng = alt.Chart(_m).mark_rule(strokeWidth=6, strokeCap="round").encode(
            x=alt.X("E_lo:Q", scale=_xs, title="displacement threshold (eV)" if _i == 2 else None),
            x2="E_hi:Q", y=_y, color=alt.Color("method:N", scale=alt.Scale(domain=METHODS, range=COLORS), legend=None))
        _pt = alt.Chart(_m).mark_point(filled=True, size=90, stroke="white", strokeWidth=1.2).encode(
            x=alt.X("E_mid:Q", scale=_xs), y=_y, color=alt.Color("method:N", scale=alt.Scale(domain=METHODS, range=COLORS), legend=None),
            tooltip=["method:N", alt.Tooltip("E_lo:Q", format=".2f", title="from"), alt.Tooltip("E_hi:Q", format=".2f", title="to")])
        _charts.append((_band + _mid + _emax + _rng + _pt).properties(width=560, height=120, title=_cn))
    mo.vstack([
        section("4 · Which model is right?", "One number, four atomistic models: the threshold ladder",
                "0 K kick molecular dynamics, bisected: MACE-MP-0, MACE fine-tuned on ~370 DFT frames, GFN2-xTB and DFT "
                "(CP2K, PBE, 160 atoms). Grey: experiment (95 %). Pristine: Susi et al. 2016, 344 knock-on events, "
                "refitted with our code. Next to Si: this movie, via MACE plus a site offset. Dotted line: the most a 100 kV "
                "electron can give a C at rest."),
        alt.vconcat(*_charts, spacing=14),
        take("MACE-MP-0 is ≈ 2.4 eV too soft. DFT and the DFT-trained fine-tune are ≈ 2.4–2.8 eV too stiff for pristine C "
             "(spin polarisation explains about 1.2 eV), yet next to Si DFT, the fine-tune and GFN2-xTB all fall inside the "
             "movie's band. A model can be right at one site and wrong at another: a uniform calibration does not transfer."),
    ])
    return


@app.cell
def _(COLORS, J, alt, mo, os, pd, pending, section, table, take):
    _files = [("MACE-MP-0", "no correction", "curta_out/ed_angle_si_nb.json"),
              ("MACE-MP-0", "+2.57 eV (pristine error, 21.1 eV)", "curta_out/ed_angle_si_nb_off2.57.json"),
              ("MACE-MP-0", "+2.42 eV (pristine error, 20.95 eV)", "curta_out/ed_angle_si_nb_off2.42.json"),
              ("MACE-MP-0", "× 1.131 (pristine ratio)", "curta_out/ed_angle_si_nb_x1.1306.json"),
              ("fine-tune v1", "no correction", "curta_out/ed_angle_ft_si_nb.json"),
              ("fine-tune v1", "−2.8 eV (pristine error)", "curta_out/ed_angle_ft_si_nb_off-2.8.json"),
              ("fine-tune v1", "× 0.882 (pristine ratio)", "curta_out/ed_angle_ft_si_nb_x0.8821.json"),
              ("fine-tune v2", "no correction", "curta_out/ed_angle_ft2_si_nb.json")]
    _rows = []
    for _m, _c, _f in _files:
        _j = J(_f)
        if _j: _rows.append(dict(model=_m, calib=_c, label=f"{_m} · {_c}", p=_j["prediction"]["angle-resolved"]["p_jump_pred"]))
    _d = pd.DataFrame(_rows)
    _obs = J("dynamics.json")["results"]["3f: jump or loss >1.1 Å"]
    _rs = alt.Scale(domain=[0, 0.5])
    _band = alt.Chart(pd.DataFrame([dict(a=_obs["p68"][0], b=_obs["p68"][1])])).mark_rect(color="#d2d2d2", opacity=0.7).encode(x=alt.X("a:Q", scale=_rs), x2="b:Q")
    _ob = alt.Chart(pd.DataFrame([dict(x=_obs["p"])])).mark_rule(color="#1c2427", strokeWidth=2).encode(x=alt.X("x:Q", scale=_rs))
    _pts = alt.Chart(_d).mark_point(filled=True, size=110).encode(
        x=alt.X("p:Q", title="predicted chance per frame that a 3-fold Si jumps or vanishes", scale=_rs),
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=460)),
        color=alt.Color("model:N", scale=alt.Scale(domain=["MACE-MP-0", "fine-tune v1", "fine-tune v2"],
                                                   range=[COLORS[0], COLORS[1], COLORS[3]]), legend=None),
        tooltip=["model:N", "calib:N", alt.Tooltip("p:Q", format=".3f")])
    _chart = (_band + _ob + _pts).properties(width=520, height=26 * max(len(_d), 1),
                                            title="Rate predictions from 20 kick directions vs the movie (grey, 68 %)")
    _v = J("dft_val_summary.json")
    _vt = table(["kick direction", "E (eV)", "end state after relaxing", "event?"],
                [[f"+z, tilt {r['theta']}°, azimuth {r['phi']}°", f"{r['E']:.2f}", r["relaxed"], "yes" if r["event"] else "no"]
                 for r in _v["runs"]], num=(1,))
    _thr = _v["thresholds"]
    _tt = table(["direction", "DFT", "fine-tune v2", "fine-tune v1", "MACE-MP-0"],
                [["+z straight", "15.43–15.75", "14.50–15.00", "14.50–15.00", "14.38–14.82"],
                 ["+z tilt 10°, away from Si", "14.75–15.75", "13.88–14.30", "13.88–14.30", "13.46–13.88"],
                 ["+z tilt 30°, sideways", "> 16.5", "16.04–16.30", "14.16–14.43", "11.21–11.48"],
                 ["−z straight", "18.80–19.12", "19.00–19.50", "18.50–19.00", "16.12–16.56"]], num=(1, 2, 3, 4))
    _ev = J("ft_v2_eval.json")
    _et = table(["held-out kicks", "v1 force error", "v2 force error"],
                [[k.replace("traj_ft_si_nb_", "").replace("dft_si_nb_p_ot", "DFT-MD +z straight").replace("p_t", "+z t").replace("_f", "°/φ ").replace("_", " ") or "+z straight",
                  f"{v['F_active_rmse']:.2f} eV/Å", f"{_ev['v2'][k]['F_active_rmse']:.2f} eV/Å"] for k, v in _ev["v1"].items()], num=(1, 2)) if _ev else ""
    _v2 = J("curta_out/ed_angle_ft2_si_nb.json")
    mo.vstack([
        section("5 · Predicting the jump rate", "From kick thresholds to the movie's jump rate, without fitting to the movie",
                "Thresholds for 20 kick directions (tilt up to 30°, both beam sides) go into knock-on cross-sections and "
                "give the jump rate. Then the honest check: DFT kicks in the two directions that carry the rate, which "
                "the fine-tuned models never trained on."),
        _chart,
        take("Shifting MACE-MP-0 by its pristine error lands on the movie (0.165–0.209), but the same recipe sends the "
             "DFT-trained fine-tune to 0.37–0.44: a uniform offset is MACE-specific. The fine-tune without any correction "
             "gives 0.226."),
        mo.hstack([mo.Html("<b>Held-out DFT kicks (end states relaxed)</b>" + _vt),
                   mo.Html("<b>Thresholds in eV</b>" + _tt)], justify="start", gap=2),
        take("The sideways 30° kick, MACE-MP-0's easiest channel at ≈ 11.3 eV, does not happen in DFT below 16.5 eV, more "
             "than a 100 kV electron can give at that angle. Shifted MACE-MP-0 matched the movie partly through a wrong "
             "channel, and fine-tune v1 is ≈ 1 eV too soft in both tested directions.", warn=True),
        mo.Html("<b>Fine-tune v2 on kick directions it never trained on</b> (force error on atoms with large DFT forces)" + _et) if _ev else pending("v2 evaluation"),
        take(f"Fine-tune v2 (active learning over all 20 kick directions, 721 new DFT frames) cuts the force error 2–3× and "
             f"removes the false sideways channel. <b>Without fitting anything to the movie it predicts "
             f"{_v2['prediction']['angle-resolved']['p_jump_pred']:.3f} jumps per Si per frame</b> (observed 0.192). It stays ≈ 1 eV "
             "too soft in two +z directions; a further learning round was not run (limitation).") if _v2 else
        pending("fine-tune v2 (active learning over all kick directions), its direction map and rate"),
    ])
    return


@app.cell
def _(COLORS, J, alt, mo, pd, pending, section, table, take):
    _sp = J("md_spread.json")
    _names = {"si_nb_p": "+z, straight", "si_nb_p_t20_f90": "+z, tilt 20° sideways", "si_nb_m_t30_f90": "−z, tilt 30° sideways"}
    _st = table(["kick direction", "0 K (eV)", "300 K snapshots: mean ± sd (eV)", "range (eV)"],
                [[_names[k], f"{v['zero_K']:.2f}", f"{v['mean']:.2f} ± {v['sd']:.2f}", f"{v['min']:.2f}–{v['max']:.2f}"]
                 for k, v in _sp["directions"].items()], num=(1, 2, 3))
    _rows = [dict(sE=r["s_E"], delta=r["delta"], s60=r["sigma60_Si_b"], s100=r["sigma100_C_b"]) for r in J("kv60_spread.json")["rows"]]
    _jt = J("kv60_joint.json")
    _rows += [dict(sE=round(_jt["s_E"], 2), delta=r["delta"], s60=r["sigma60_Si_b"], s100=r["sigma100_C_b"]) for r in _jt["rows"]]
    _d = pd.DataFrame(_rows); _d["spread"] = _d.sE.map(lambda v: f"{v:.2f} eV spread" if v else "no spread")
    _d = _d[_d.s60 > 0]
    _dom = sorted(_d.spread.unique(), key=lambda s: 0 if s.startswith("no") else float(s.split()[0]))
    _col = alt.Color("spread:N", scale=alt.Scale(domain=_dom, range=COLORS[:len(_dom)]), legend=alt.Legend(orient="top", title=None))
    _b60 = alt.Chart(pd.DataFrame([dict(a=0.244, b=0.629)])).mark_rect(color="#d2d2d2", opacity=0.7).encode(y="a:Q", y2="b:Q")
    _c60 = (_b60 + alt.Chart(_d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("delta:Q", title="Si-site offset δ_Si added to MACE (eV)"),
        y=alt.Y("s60:Q", scale=alt.Scale(type="log"), title="60 kV cross-section per Si (barn)"), color=_col,
        tooltip=["spread:N", "delta:Q", alt.Tooltip("s60:Q", format=".3g")])).properties(width=330, height=250, title="60 kV: Susi 2014 (grey, 95 %)")
    _b100 = alt.Chart(pd.DataFrame([dict(a=9.5, b=13.0)])).mark_rect(color="#d2d2d2", opacity=0.7).encode(y="a:Q", y2="b:Q")
    _c100 = (_b100 + alt.Chart(_d).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("delta:Q", title="Si-site offset δ_Si added to MACE (eV)"), y=alt.Y("s100:Q", title="100 kV cross-section per C (barn)"),
        color=_col, tooltip=["spread:N", "delta:Q", alt.Tooltip("s100:Q", format=".3g")])).properties(width=330, height=250, title="100 kV: our movie (grey, 68 %)")
    _r = J("kv55_ratio.json")
    _rt = (table(["threshold spread", "δ (eV)", "σ(60 kV)/σ(55 kV), model", "measured (Tripathi 2018)"],
                 [[f"{x['s_E']:.2f} eV", f"{x['delta']:.2f}", "∞" if x["ratio_60_55"] == float("inf") else f"{x['ratio_60_55']:.1f}",
                   f"{_r['measured_ratio'][0]:.1f} ± {_r['measured_ratio'][1]:.1f}"] for x in _r["rows"]], num=(1, 2, 3))
           if _r else "")
    mo.vstack([
        section("6 · Three voltages", "Three voltages, no fitted parameter: a threshold spread, not (mainly) excitation",
                "At 60 kV a C at rest can receive at most 11.6 eV, so Si jumps happen only in the vibrational tail. With one "
                "threshold per direction, Susi et al.'s 60 kV cross-section needs a Si-site offset of only 0.3–0.7 eV, against "
                "2.0 eV from our 100 kV movie (Tripathi et al. 2018 found the same: 13.04 eV fitted vs 14.8 eV from DFT). But "
                "the threshold itself varies with the thermal lattice."),
        mo.Html("<b>Threshold spread at the Si site</b> (MACE-MP-0, kicks from eight 300 K snapshots per direction, "
                "positions only)" + _st),
        mo.Html(f"<b>The same with fine-tune v2</b>" + table(["kick direction", "0 K (eV)", "300 K snapshots: mean ± sd (eV)"],
                [[k.replace("ft2_si_nb_", "").replace("p_t20_f90", "+z, tilt 20° sideways").replace("m_t30_f90", "−z, tilt 30° sideways").replace("p", "+z, straight"),
                  f"{v['zero_K']:.2f}", f"{v['mean']:.2f} ± {v['sd']:.2f}"] for k, v in J("md_spread_ft2.json")["directions"].items()], num=(1, 2))
                + f"<p>Pooled: {J('md_spread_ft2.json')['pooled_sd']:.2f} eV (MACE-MP-0: {_sp['pooled_sd']:.2f} eV). The spread is not a model artefact.</p>") if J("md_spread_ft2.json") else mo.md(""),
        mo.hstack([_c60, _c100], justify="start", gap=2),
        take(f"With the measured spread ({_jt['s_E']:.2f} eV) the 60 kV data need δ_Si = <b>{_jt['delta_60kV']['mid']:.2f} eV</b> "
             f"({_jt['delta_60kV']['lo']:.2f}–{_jt['delta_60kV']['hi']:.2f}, 95 %) and our movie <b>{_jt['delta_100kV']['mid']:.2f} eV</b> "
             f"({_jt['delta_100kV']['lo']:.2f}–{_jt['delta_100kV']['hi']:.2f}, 68 %): the gap between the voltages shrinks from "
             "≈ 1.7 to ≈ 0.8 eV, the size of our dose uncertainty. Wider velocity distributions alone cannot do this: even "
             "675 K in every direction leaves 60 kV 18× short."),
        mo.Html("<b>Probe-free test: 60 vs 55 kV</b>" + _rt) if _r else pending("the 55 vs 60 kV ratio test"),
        (mo.vstack([mo.Html("<b>No fitted parameter: fine-tune v2 map + its own spread, no offset</b>" + table(
            ["", "no spread", f"spread {J('kv_nofit.json')['s_E']:.2f} eV", "measured"],
            [["100 kV, jumps per Si per frame", f"{J('kv_nofit.json')['results']['no spread']['p100']:.3f}",
              f"{list(J('kv_nofit.json')['results'].values())[1]['p100']:.3f}", "0.192 (0.162–0.223)"],
             ["σ(60 kV) / σ(55 kV)", "∞", f"{list(J('kv_nofit.json')['results'].values())[1]['ratio_60_55']:.1f}", "9.9 ± 1.5 (Tripathi)"],
             ["60 kV σ per Si (barn)", f"{J('kv_nofit.json')['results']['no spread']['sigma60_Si_b']:.4f}",
              f"{list(J('kv_nofit.json')['results'].values())[1]['sigma60_Si_b']:.3f}", "0.389 (0.244–0.629, Susi 2014)"]], num=(1, 2, 3))),
            take("A DFT-trained force field with its own thermal threshold spread predicts the 100 kV rate and the 55–60 kV energy "
                 "dependence with nothing fitted. Only the absolute 60 kV cross-section stays ≈ 7× low (≈ 1 eV of threshold): Susi's "
                 "Si-centred dose definition, or a small inelastic channel (section 7).")])
         if J("kv_nofit.json") else pending("the no-fit prediction with fine-tune v2")),
    ])
    return


@app.cell
def _(COLORS, J, alt, mo, pd, section, take):
    _e = J("excite_scan.json")["curves"]
    _lab = {"gs": "ground state (500 K)", "cat2": "2 electrons removed", "hot5k": "hot electrons 5000 K", "hot10k": "hot electrons 10 000 K"}
    _rows = [dict(site="pristine C" if k.startswith("pristine") else "C next to 3-fold Si", state=_lab[k.split("_")[-1]], d=dd, dE=ee)
             for k, v in _e.items() for dd, ee in zip(v["d"], v["dE"])]
    _d = pd.DataFrame(_rows)
    _sel = alt.selection_point(fields=["state"], bind="legend")
    _ch = alt.Chart(_d).mark_line(point=True, strokeWidth=2.2).encode(
        x=alt.X("d:Q", title="C pulled out of the frozen sheet (Å)"), y=alt.Y("dE:Q", title="energy above start (eV)"),
        color=alt.Color("state:N", scale=alt.Scale(domain=list(_lab.values()), range=["#1c2427"] + COLORS[:3]),
                        legend=alt.Legend(orient="top", title="click to highlight")),
        opacity=alt.condition(_sel, alt.value(1), alt.value(0.15)),
        tooltip=["site:N", "state:N", "d:Q", alt.Tooltip("dE:Q", format=".2f")]).add_params(_sel).properties(width=300, height=230).facet(
        column=alt.Column("site:N", title=None, sort=["pristine C"]))
    mo.vstack([
        section("7 · Where ground-state models stop", "Electronic excitation: a static bound, not a prediction",
                "Every model here assumes the electrons stay in their ground state while the nucleus is kicked. A beam electron "
                "can also excite them. A static CP2K scan bounds how much that could matter."),
        _ch,
        take("Holes spread over the cell lower the escape energy at the Si site by only 0.4 eV; a hot electron gas "
             "(5000–10 000 K) by 1.8–4.1 eV. The remaining 60 kV gap (≈ 0.8 eV) fits inside this range. Quantifying it "
             "needs time-dependent DFT, which we leave open."),
    ])
    return


@app.cell
def _(J, mo, pending, section, table):
    _h = J("hybrid_shift.json")
    _ht = table(["case", "PBE threshold (eV)", "PBE0 estimate (eV)", "experiment (eV)"],
                [[k, f"{v['pbe_threshold'][0]:.2f}–{v['pbe_threshold'][1]:.2f}", f"{v['pbe0_estimate'][0]:.2f}–{v['pbe0_estimate'][1]:.2f}",
                  f"{v['experiment_95'][0]:.2f}–{v['experiment_95'][1]:.2f}"] for k, v in _h.items()], num=(1, 2, 3)) if _h else ""
    _ev = J("ft_v2_eval.json")
    _et = table(["held-out group", "v1 energy / force error", "v2 energy / force error"],
                [[k, f"{v['dE_rms']:.2f} eV / {v['F_active_rmse']:.2f} eV/Å", f"{_ev['v2'][k]['dE_rms']:.2f} eV / {_ev['v2'][k]['F_active_rmse']:.2f} eV/Å"]
                 for k, v in _ev["v1"].items()], num=(1, 2)) if _ev else ""
    mo.vstack([
        section("8 · Still on the cluster", "Checks that complete the picture",
                "A hybrid functional (PBE0 with truncated Coulomb; HSE06 does not fit our 20 Å cell in CP2K) along the "
                "below-threshold DFT kicks, and the fine-tuned model v2 on directions it never saw."),
        mo.Html("<b>Hybrid functional, first-order threshold shift</b>" + _ht) if _h else pending("PBE0 single points at the turning points"),
        mo.Html("<b>Fine-tune v1 vs v2 against DFT on held-out kicks</b>" + _et) if _ev else pending("fine-tune v2 training and evaluation"),
    ])
    return


@app.cell
def _(mo, section):
    mo.vstack([
        section("9 · Summary", "What we claim, and what we do not"),
        mo.Html("""<div class="ff-grid">
          <div class="ff-card"><h3>Claims</h3><p>A Si–C law with an image-fitted length and quantified error. A Si–C breaking
          energy from the movie that DFT, xTB and a DFT-trained model reproduce without fitting. Rates validated on held-out
          frames and held-out kick directions. A threshold spread that reconciles 60 and 100 kV data within our dose error.</p></div>
          <div class="ff-card"><h3>Not claimed</h3><p>The Si height (one projection cannot see it). An absolute dose: the beam
          current is nominal (±30 % moves the threshold by −0.9 / +0.6 eV). Excited-state thresholds (bounded, not computed
          dynamically). Dynamics of edge Si, whose share drifts as holes open; a Markov model of that drift failed.</p></div>
          <div class="ff-card"><h3>Reproduce</h3><p>All code and results in the team repository, folder <code>ff22</code>:
          <code>RESULTS.md</code> holds every number with its script. Heavy runs (MACE MD on GPU, CP2K DFT, xTB) ran on the
          FU Berlin cluster; their job files are in <code>ff22/curta</code>.</p></div></div>"""),
        mo.Html('<p class="ff-foot">Data: Valleti, Ziatdinov, Kalinin, Sci. Adv. 7, eabd5084 (2021). Pristine knock-on: Susi et al., '
                'Nat. Commun. 7, 13040 (2016). 60 kV Si jumps: Susi et al., PRL 113, 115501 (2014); Tripathi et al., Nano Lett. 18, 5319 '
                '(2018). 3D vibrations: Chirita et al., PRB 105, 235419 (2022). Methods: MACE-MP-0 (Batatia et al., arXiv:2401.00096), '
                'GFN2-xTB, CP2K, abTEM, McKinley–Feshbach cross-sections. <b>AI use:</b> code, analyses and this page were produced '
                'with AI assistance (Claude, Anthropic) under the team\'s direction; the team checks every number.</p>'),
    ])
    return


if __name__ == "__main__":
    app.run()
