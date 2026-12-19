"""Human-readable scientific summaries. Store all experimental prediction rows privately."""
from .evidence import PANEL_ORDER, SETTINGS, SIDES, gate_location, losses

VARIANTS = {
    "nominal": "Nominal gate", "affine": "Affine gate",
    "small": "Gate × 0.8", "large": "Gate × 1.2", "shift_minus": "Sample at E − 2 meV",
    "shift_plus": "Sample at E + 2 meV", "reversed": "Reversed bias",
    "broad": "3 meV smoothing", "total": "Total IPT intensity",
    "negative": "Negative gates", "positive": "Positive gates"}
MODES = {"standard": "±36, 1.5", "broad": "±36, 3", "wide": "±60, 1.5"}


def f(x, n=3):
    return "—" if x is None else f"{x:.{n}f}".replace("-", "−")


def seq(values, n=3):
    return " / ".join(f(v, n) for v in values)


def triple(p):
    return "—" if p is None else f"({p[0]:.2f}°, {p[1]:g}, {p[2]:.1f})"


def table(out, header, rows):
    def write(row):
        if len(row) != len(header):
            raise ValueError("Missing table column")
        out.append("| " + " | ".join(map(str, row)) + " |")
    write(header)
    write(["---"] * len(header))
    for row in rows:
        write(row)
    out.append("")


def primary(panels):
    return {n: panels[n]["matching"]["primary"] for n in PANEL_ORDER}


def controls_table(out, controls):
    out += ["## Control draws from the synthetic training population", "",
            "Each cell gives the minimum, median and maximum. P is the registered profiled matcher. "
            "The PCA residual is in standardized feature units. Loss and correlations are dimensionless. "
            "The root mean square (RMS) difference uses spectra with unit column mean. "
            "The [aggregate record](provenance.json) also gives 5th and 95th percentiles. "
            "The draws provide context for model shift. They cannot calibrate real errors.", ""]
    rows = []
    for name in ("easy", "medium", "hard", "overall"):
        r = controls[name]
        rows.append([name, f'{r["exact"]}/{r["n"]}',
                     *(seq([r[m][k] for k in (0, 2, 4)])
                       for m in ("rho", "dynamic", "rms", "a3_loss", "pca_rms"))])
    table(out, ["Level", "P exact", "P ρ", "Gate variation ρ", "RMS", "A3 loss", "A4 PCA residual"], rows)


def fit_table(out, panels, comparisons):
    fits = primary(panels)
    out += ["## What drives the correlations", "",
            "The same 73 energies enter each gate column. Gate variation subtracts the gate average at "
            "each energy from each image. Static ρ uses the measured gate average itself, repeated over "
            "gate. It describes background shape in sample. It is unavailable as an independent prediction. "
            "Counts give the number of triples within 0.01 and 0.03 of P out of 86, without statistical coverage.", ""]
    table(out, ["Scan", "Gates", "P ρ", "Gate variation ρ", "Static ρ", "RMS", "Gap to second", "Counts"],
          [[name, panels[name]["matching"]["n_gate"], *(f(p[k], 4) for k in ("rho", "dynamic", "static", "rms")),
            f(p["rho"] - p["second"]["rho"], 5), seq(p["competitive"], 0)] for name, p in fits.items()])
    out += ["Energy bands are in meV, using absolute bias. Each entry sums the globally normalized "
            "inner product within a band. The three columns add to ρ before rounding. The last three "
            "columns subtract the runner-up's contributions at its own calibration.", ""]
    table(out, ["Scan", "≤5", "(5, 20]", "(20, 36]", "Δ ≤5", "Δ (5, 20]", "Δ (20, 36]"],
          [[name, *(f(v, 4) for v in p["bands"]),
            *(f(a - b, 4) for a, b in zip(p["bands"], p["second"]["bands"], strict=True))]
           for name, p in fits.items()])
    out += ["## Registered changes to the fit", "",
            "All values are Pearson correlations. Only the nominal and affine versions nest in P "
            "at unchanged support and smoothing. Scaling the gate also changes which columns enter. "
            "For transfer, carry both the material and the gate law to the opposite side, excluding zero. "
            "The high-resolution scan has too little positive range. A dash indicates unavailable evidence.", ""]
    variants = [panels[name]["matching"]["variants"] for name in PANEL_ORDER]
    rows = [[label, *(f(v.get(k, {}).get("rho"), 4) for v in variants)] for k, label in VARIANTS.items()]
    for key, label in (("negative", "Negative → positive"), ("positive", "Positive → negative")):
        rows.append([label, *(f(v.get(key, {}).get("transfer"), 4) for v in variants)])
    table(out, ["Scenario", *PANEL_ORDER], rows)
    out += ["For each parameter separately, these are all values represented among triples within "
            "0.01 of P. The Cartesian product would include untested or inferior combinations. "
            "The gate slope a is in V per filling at neutrality, after undoing the short-sweep scaling.", ""]
    rows = []
    for name, p in fits.items():
        pts = [r for r in p["material"] if p["rho"] - r["rho"] <= .01]
        factor = panels[name]["matching"]["factor"]
        axes = [sorted({r["point"][i] for r in pts}) for i in range(3)]
        axes.append(sorted({r["eta"][1] / factor for r in pts}))
        rows.append([name, *(", ".join(f"{v:g}" for v in values) for values in axes)])
    table(out, ["Scan", "θ (degrees)", "ε", "w₀/w₁", "a (V)"], rows)
    out += ["For each pair the loss is the drop in ρ for the named scan at the other scan's "
            "material, after independent profiling of the gate calibration. Only the first row "
            "is a repeat. Intersections count shared triples at each resolution.", ""]
    names = ("Wong low / Wong high", "Wong low / Oh", "Wong high / Oh")
    table(out, ["First / second", "Loss on first", "Loss on second", "Within 0.01", "Within 0.03"],
          [[key, f(comparisons[key]["loss_one_at_two"], 5), f(comparisons[key]["loss_two_at_one"], 5),
            *comparisons[key]["overlap"]] for key in names])


def run_text(v):
    windows = v["pin"]["4"]["runs"]
    return ", ".join(f'{r["start"]:.2f}–{r["end"]:.2f}' +
                     ("*" if r["left_censored"] or r["right_censored"] else "") for r in windows) or "none"


def physical_table(out, panels):
    out += ["## Physical measurements on common support", "",
            "Read each row outward on one filling side, with 30 points from 0.1 to 3.0. "
            "P and nominal use the same physical signal with different gate laws. IPT uses P's material at "
            "the same fillings under either law. The 3, 4 and 5 meV columns give the fraction of dominant "
            "peaks within that distance from zero. Run bounds use midpoints in absolute filling. "
            "An asterisk marks censoring. Central weight is the mean fraction in ±5 meV. Imbalance is "
            "the signed outer-weight difference divided by its sum, after reflecting hole energies. "
            "Multiple and edge are fractions with at least two resolved peaks or a dominant peak at "
            "35–36 meV in magnitude. Mirror compares opposite sides after reflecting energy.", ""]
    rows, jumps, mirrors = [], [], []
    for name in PANEL_ORDER:
        panel = panels[name]
        phy = panel["matching"]["physical"]
        obs = phy["primary"]["observed"]
        nominal = phy["nominal"]["observed"]
        model = phy["primary"]["model"]
        mirrors.append([name, *(f(v["mirror"]) for v in (obs, nominal, model))])
        for side, sign in zip(SIDES, (-1, 1), strict=True):
            if side not in obs:
                continue
            for label, source in (("P", obs), ("Nominal", nominal), ("IPT", model)):
                v = source[side]
                if v["n"] != 30:
                    raise ValueError("Unexpected diagnostic support")
                rows.append([name, side, label, seq([v["pin"][k]["fraction"] for k in ("3", "4", "5")]),
                             run_text(v), *(f(v[k]) for k in ("central", "asym", "multiple", "edge"))])
                for jump in v["jumps"]:
                    if label == "IPT":
                        continue
                    nu = sign * jump["at"]
                    g, tick = gate_location(nu, panel) if label == "P" else (None, None)
                    jumps.append([name, side, label, f(nu, 2), f(jump["dE"], 1), f(g, 2), f(tick, 2)])
    table(out, ["Scan", "Side", "Law or model", "3 / 4 / 5 meV", "4 meV runs",
                "Central", "Imbalance", "Multiple", "Edge"], rows)
    table(out, ["Scan", "Mirror P", "Mirror nominal", "Mirror IPT"], mirrors)
    out += ["### All measured jumps of at least 8 meV in magnitude", "",
            "These are switches of the largest peak, including edge effects. No switch qualifies as "
            "a confirmed first return under the A3 rules. ΔE′ is the outward change in sign(ν) × E. "
            "The last two columns convert P's frozen midpoints through its own gate law, then through "
            "the figure ticks reported in the dataset. This post-disclosure unit conversion does not "
            "locate new peaks. Tick coordinates and the midpoint positions are approximate.", ""]
    table(out, ["Scan", "Side", "Law", "Signed ν", "ΔE′ (meV)", "Gate (V)", "Tick ν"], jumps)


def comparators(out, panels):
    out += ["## Unchanged feature and classifier diagnostics", "",
            "A3 used fallback features in all three families on every eligible scan. Pinned fraction, "
            "median absolute peak energy (meV) and central fraction are on the separate ±60 meV support. "
            "Discrepancies use the fitted synthetic scales in that order. Family losses are the corresponding "
            "Huber contributions. Their mean is the total loss. None are experimental standard errors.", ""]
    rows = []
    for name in PANEL_ORDER:
        if "a3" not in panels[name]:
            continue
        z = panels[name]["a3"]
        keys = ("pinfrac", "medabsE", "Lall")
        rows.append([name, *(f(z["features"][k]) for k in keys), seq([z["z"][k] for k in keys], 2),
                     seq([z["families"][k] for k in ("geometry", "energy", "weight")], 2), f(z["loss"])])
    table(out, ["Scan", "Pinned", "Median energy", "Central", "Discrepancies", "Family losses", "Loss"], rows)
    out += ["A4 uses its original features. Δ denotes original top-two logit margin minus margin "
            "after replacing the indicated block by its training mean with class identities fixed. "
            "Correlated features can give opposing or nonadditive effects. No logit is a probability.", ""]
    rows = []
    for name in PANEL_ORDER:
        if "a4" not in panels[name]:
            continue
        z = panels[name]["a4"]
        rows.append([name, f(z["rms"]), f(z["margin"]),
                     *(f(z["margin_loss"][k]) for k in ("map", "fermi", "dos"))])
    table(out, ["Scan", "PCA residual", "Margin", "Δ map", "Δ near zero", "Δ gate mean"], rows)


def theory_tables(out, qmc, paired):
    out += ["## CT-QMC and IPT", "",
            "Group 2 is primary. The other groups vary the Hamiltonian, strain, phase or temperature. "
            "1b changes only the ambiguous −2 spectrum in group 1. Group 5 contributes only its "
            "nonpositive side. The common grid has 61 points including zero, or 26 for group 5. "
            "The two projections compare the same QMC total to an IPT total or an IPT f projection. "
            "Each entry lists the nearest model triple (θ, ε, w₀/w₁) and correlation. "
            "These are descriptive matches between calculations. Energy limit and smoothing σ are in meV.", ""]
    rows = []
    for group, d in qmc.items():
        for mode in SETTINGS:
            best = [d[mode][k]["top"][0] for k in ("total", "f")]
            rows.append([group, MODES[mode], *(triple(x["point"]) + ", " + f(x["rho"], 4) for x in best)])
    table(out, ["Group", "Window, σ", "Total and ρ", "f and ρ"], rows)
    out += ["Values below are QMC / nearest total IPT at ±36 meV and 1.5 meV smoothing. "
            "Pin uses the 4 meV threshold. Exit is the first departure from it. R1 and R2 are "
            "confirmed returns. W1 measures the local plateau relative to its post-return energy. "
            "Positions and widths use outward filling. J1 and ΔE₇₀ are in meV. A dash indicates "
            "a missing landmark. The two signs share a fit and are dependent.", ""]
    rows = []
    for group, d in qmc.items():
        total = d["standard"]["total"]
        for side in SIDES:
            if side not in total:
                continue
            m = total[side]["metrics"]
            rows.append([group, side, *(seq([m[k]["qmc"], m[k]["best"]], 3 if k == "fraction_4" else 2)
                                        for k in ("fraction_4", "first_exit", "R1", "R2", "W1", "J1", "de70"))])
    table(out, ["Group", "Side", "Pin", "Exit", "R1", "R2", "W1", "J1", "ΔE₇₀"], rows)
    out += ["### Group 2 and the full grid", "",
            "The first two columns of measurements use hole / electron order. The remaining columns "
            "summarize all defined IPT total readouts on the hole side in the standard window. "
            "Ranges describe the finite grid. They exclude unresolved landmarks and have no sampling "
            "interpretation. Slopes compare adjacent ε values at fixed geometry, per unit increase in ε. "
            "Counts are positive / zero / negative, with a numerical threshold of 10⁻¹⁰.", ""]
    rows = []
    labels = {"fraction_3": "3 meV fraction", "fraction_4": "4 meV fraction", "fraction_5": "5 meV fraction",
              "first_exit": "First exit", "longest_4": "Longest complete 4 meV run", "W1": "W1",
              "R1": "R1", "R2": "R2", "J1": "J1 (meV)", "J2": "J2 (meV)", "de70": "ΔE₇₀ (meV)",
              "central": "Central", "asym": "Imbalance", "multiple": "Multiple", "edge": "Edge"}
    total = qmc["2"]["standard"]["total"]
    for key, title in labels.items():
        h, e = [total[side]["metrics"][key] for side in SIDES]
        s = total["holes"]["slopes"][key]
        rows.append([title, seq([h["qmc"], e["qmc"]]), seq([h["best"], e["best"]]), h["n"],
                     seq([h[k] for k in ("lo", "median", "hi")]), f(s["median"]),
                     seq([s["positive"], s["n"] - s["positive"] - s["negative"], s["negative"]], 0)])
    table(out, ["Measure", "QMC", "Nearest IPT", "Defined", "Min / median / max", "Median slope", "Signs"], rows)
    out += ["### Exploratory paired change from ε = 6 to 10", "",
            "Each cell gives the median paired change and the number of increases / decreases. "
            "Zero changes are implicit in the pair count. Full-map ρ uses both signs. Other changes "
            "use the positive side. Dense pairs have a node within 0.025 of each 0.1 step from 0.7 to 2.1 "
            "in both templates. J1 and ΔE₇₀ are in meV. Complete ranges, counts and the missing-node "
            "audit are in [provenance.json](provenance.json). These contrasts were proposed after "
            "the initial theory analysis.", ""]
    rows = []
    for mode in SETTINGS:
        for projection in ("total", "f"):
            for label in ("all", "well_sampled"):
                d = paired[mode][projection][label]
                cells = []
                for key in ("rho", "fraction_4", "first_exit", "R1", "W1", "local_end", "J1", "de70"):
                    stat = d[key]
                    if stat["n"] != d["n"]:
                        raise ValueError("Label incomplete pairs before export")
                    cells.append(f'{f(stat["median"])} ({stat["positive"]}/{stat["negative"]})')
                rows.append([MODES[mode], projection, "all" if label == "all" else "dense", d["n"], *cells])
    table(out, ["Window, σ", "IPT", "Pairs", "n", "ρ", "Pin", "Exit", "R1", "W1", "R1 + W1", "J1", "ΔE₇₀"], rows)


def public_tables(comparison, controls, qmc, paired):
    out = ["# Phase 4 numerical supplement", "",
           "Read with the [report and data credits](../../../notes/phase4/report.md), "
           "[locked methods](../../../notes/phase4/methods.md) and "
           "[run ledger](../../../notes/phase4/log.md). These are derived summaries of four STM "
           "maps and two simulation sources. No measurement is an independent replicate merely "
           "because it contributes multiple gates, signs or processing choices.", ""]
    controls_table(out, controls)
    fit_table(out, comparison["panels"], comparison["comparisons"])
    physical_table(out, comparison["panels"])
    comparators(out, comparison["panels"])
    theory_tables(out, qmc, paired)
    return "\n".join(out)


def private_tables(panels):
    """Never export these prediction rows. The user can inspect them in the private run."""
    out = ["# Private frozen estimates", "",
           "Local review only. Gate terms b, a and c use V, V per filling and V per squared filling. "
           "Material triples list θ, ε and w₀/w₁. Dashes denote unsupported applications.", ""]
    for name in PANEL_ORDER:
        panel = panels[name]
        m = panel["matching"]
        p = m["primary"]
        out += ["## " + name, "", f'Reported angle {panel["reported"]:.2f}°. '
                f'P estimate minus reported angle {f(panel["residual"], 2)}°.', ""]
        rows = []
        for k, v in [("Primary", p), *[(label, m["variants"].get(s)) for s, label in VARIANTS.items()]]:
            if v is not None:
                rows.append([k, triple(v["point"]), seq([x / m["factor"] for x in v["eta"]], 4), f(v["rho"], 5),
                             triple(v["second"]["point"]), f(v["second"]["rho"], 5), f(v.get("transfer"), 5)])
        table(out, ["Scenario", "Triple", "b / a / c", "ρ", "Second", "Second ρ", "Transfer"], rows)
        table(out, ["Comparator", "Triple"], [[k, triple(v)] for k, v in panel["frozen"].items()])
        gaps = losses(p)
        table(out, ["Triple", "Loss", "b / a / c"],
              [[triple(v["point"]), f(gaps[tuple(v["point"])], 6), seq([x / m["factor"] for x in v["eta"]], 4)]
               for v in p["material"]])
    return "\n".join(out)
