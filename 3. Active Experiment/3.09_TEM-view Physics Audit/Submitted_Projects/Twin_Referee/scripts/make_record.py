"""Builds the record the court page's chatbot answers from, and that its referee checks the answers against.

    python scripts/make_record.py      # docs/court/record.js (for the page) and proxy/record.json (for the server)

Each entry has an id the model must cite ([L:heating], [N:shot_noise], ...), the text it may use, where the page shows it and the
file that holds the evidence. Everything is read from docs/court/data.js and calib-data.js, which scripts/export_court.py and
scripts/import_calibration.py build from the logs, so the chatbot sees exactly what the page shows and nothing else.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COURT = ROOT / "docs" / "court"
REPO = "https://github.com/tammy357/microscopy-challenge-3.9"
REPO37 = "https://github.com/tammy357/microscopy-challenge-3.7"


def load(name):
    s = (COURT / name).read_text()
    return json.loads(s[s.index("{"):s.rindex("}") + 1])


def g(x, n=4):
    return f"{x:.{n}g}" if isinstance(x, float) else str(x)


def human(k):
    return k.split("-", 1)[1].replace("-", " ") if "-" in k else k


def build():
    C, K = load("data.js"), load("calib-data.js")
    E = []
    add = lambda i, kind, text, go=None, ev=None: E.append(dict(id=i, kind=kind, text=" ".join(text.split()), go=go, evidence=ev))

    add("T:entries", "fact", "Two linked entries to the Machine Learning for Microscopy Hackathon 3 (December 2026): Twin Referee, for challenge 3.9 "
        "(TEM-view Physics Audit), in which an AI agent runs experiments on the TEM-view digital twin of an electron microscope and plain "
        "code decides whether 14 laws of physics hold; and Calibrate, then cross-examine, for challenge 3.7 (TEM/STEM Instrument "
        "Calibration), which recovers a mystery instrument's profile with TEM-view and tests what a calibration with it gets wrong.",
        dict(tab="replay"), REPO)
    au = C["audits"]
    for l in C["laws"]:
        cites = "; ".join(c["text"] for c in l["cites"])
        add(f"L:{l['id']}", "law",
            f"Law '{l['statement']}'. Measures {l['quantity']}; allowed {l['band'][0]} to {l['band'][1]}. Why this range: {l['why_band']} "
            f"Verdict on TEM-view as supplied: {au['original'][l['id']]}; on the repaired twin: {au['repaired'][l['id']]}. "
            + (f"Finding: {human(l['finding'])}; fix: {human(l['fix'])}. " if l.get("finding") else "") + f"Sources: {cites}.",
            dict(tab="laws", sel=f"#law-{l['id']}"), f"{REPO}/blob/main/findings/{l['finding']}.md" if l.get("finding") else None)
    for f in sorted({l["finding"] for l in C["laws"] if l.get("finding")}):
        laws = [l for l in C["laws"] if l["finding"] == f]
        add(f"F:{f[:2]}", "finding", f"Finding {f[:2]}, {human(f)}: TEM-view breaks {'; '.join(repr(l['statement']) for l in laws)}. "
            f"The fix '{human(laws[0]['fix'])}' makes the law hold again.", dict(tab="laws", sel=f"#law-{laws[0]['id']}"),
            f"{REPO}/blob/main/findings/{f}.md")
    add("F:07", "finding", "Finding 07, outside the 14 laws, from the challenge's scripting question (do the knob readings and the true "
        "state ever disagree in ways a user cannot see?): in one TEM-view session an image can depend on what was simulated before. "
        "TEM-view caches projected potentials under a key that rounds the pixel size to 1e-4 Å (maps() in js/sim.js), so a TEM image asked "
        "for at magCal 0.96885 right after 0.96876 is the 0.96876 image, bit for bit; a new session gives the right image, which differs by "
        "up to 2.7 % of the mean intensity. Ordinary use never meets it; calibration does, and in the 3.7 entry it made magCal about 70 "
        "times less accurate (errors up to 3.6e-4 instead of 5e-6) until every change of magnification got a new session. The fix is one "
        "line: key the cache with the full-precision pixel size.", None, f"{REPO}/blob/main/findings/07-cache-history.md")
    for c in C["claims"]:
        first = c["evidence"].split()[0].rstrip(",") if c.get("evidence") else None
        add(f"N:{c['id']}", "recorded number", f"{c['claim']}: {c['value']}" + (f" ({c['how']})" if c.get("how") else "") + ".", None,
            f"{REPO}/blob/main/{first}" if first and "/" in first else None)
    for f in C["faults"]:
        add(f"P:{f['id']}", "planted fault", f"Planted fault '{f['what']}': laws that should break {f['should_break'] or 'none'}; "
            f"accused {f['accused'] or 'none'}; outcome {f['outcome']}.", dict(tab="robust", sel="#faultTable"))
    for k, s in enumerate(C["sessions"]):
        t = f"Session '{s['title']}' ({len(s['rows'])} logged rows)."
        if s.get("sealed"):
            z = s["sealed"]
            t += f" Sealed answer: {z.get('what', '')}; laws that should break {z['should_break'] or 'none'}; the agent accused {z['accused'] or 'none'}; right: {z['right']}."
        add(f"S:{k}", "session", t, dict(tab="replay", session=k))
    m1 = C["m1"]["summary"]
    add("T:agent", "fact", f"Pre-registered dose test with Claude Sonnet 5.5: on TEM-view as supplied (no shot noise) it chose a dose that works in "
        f"{m1['unguarded']['success']} of {m1['unguarded']['runs']} runs (doses {m1['unguarded']['doses']}); with the referee's report, "
        f"{m1['guarded']['success']} of {m1['guarded']['runs']} (doses {m1['guarded']['doses']}); on the repaired twin, "
        f"{m1['repaired']['success']} of {m1['repaired']['runs']}.", dict(tab="play"))
    fa = sum(any(a not in f["should_break"] for a in f["accused"]) for f in C["faults"])
    sealed = [s for s in C["sessions"] if s.get("sealed")]
    add("T:summary", "fact", f"{len(C['laws'])} laws. TEM-view as supplied breaks {sum(v == 'BROKEN' for v in au['original'].values())} of them in the "
        f"standard audit; the repaired twin breaks {sum(v == 'BROKEN' for v in au['repaired'].values())}. {len(C['faults'])} planted faults: "
        f"{sum(f['outcome'] == 'named' for f in C['faults'])} named, {fa} with a false accusation. {len(sealed)} sealed rounds: the agent named "
        f"the fault in {sum(bool(s['sealed']['should_break']) and s['sealed']['right'] for s in sealed)} of the "
        f"{sum(bool(s['sealed']['should_break']) for s in sealed)} rounds where a law could see it, cleared "
        f"{sum('nothing was planted' in (s['sealed'].get('what') or '') and not s['sealed']['accused'] for s in sealed)} clean twins, and missed "
        f"{sum(not s['sealed']['should_break'] and 'nothing was planted' not in (s['sealed'].get('what') or '') for s in sealed)} fault that no law "
        f"looks at. Valency MCP Bond: {C['bond']['resolve']} of "
        f"{C['bond']['sources']} sources resolve, {C['bond']['calls']} calls.", dict(tab="robust"))
    add("T:method", "fact", "How the referee works: the agent proposes experiments; plain code runs them on the twin, logs every result in a "
        "hash-chained record before anyone sees it, and applies each law's limits set before testing. A law is BROKEN only when two "
        "independent experiments break it; one break is 'broken once', a warning. The page's Verify button recomputes every fingerprint.",
        dict(tab="replay", sel="#bVerify"))

    # challenge 3.7
    UNIT = dict(CsUnc=" mm", Cc=" mm", dE=" eV", convTEM=" mrad", sourceSize=" Å", ellipAng="°", scanShear="°")
    FROM = dict(CsUnc="the TEM focal series", convTEM="the TEM focal series", magCal="the TEM focal series and the HAADF-STEM image together",
                camLCal="the gold diffraction pattern", ellip="the gold diffraction pattern", ellipAng="the gold diffraction pattern",
                sourceSize="the HAADF-STEM image", scanAspect="the HAADF-STEM image", scanShear="the HAADF-STEM image")
    for p, v in K["profile"].items():
        sd, u = K["sd"].get(p), UNIT.get(p, "")
        add(f"C:{p}", "calibration (3.7)", f"Challenge 3.7, mystery-A instrument: {p} = {v}{u}" +
            (f", standard uncertainty {g(sd, 2)}{u}, read from {FROM[p]}." if sd is not None else
             ", not identifiable on its own: only the focal spread is in the data, and this value is the point on the curve of constant "
             "focal spread with the best expected score."), dict(tab="calib"), f"{REPO37}/blob/main/docs/calibration-certificate.md")
    sp = K["split"]
    add("C:focal_spread", "calibration (3.7)", f"Challenge 3.7: focal spread D = {g(K['focal_spread'], 5)} Å, standard uncertainty "
        f"{g(K['sd']['focal_spread_A'], 2)} Å. TEM-view uses Cc and dE only through D, so the images are identical along the curve of constant D; "
        f"the submitted Cc {g(sp['Cc'], 4)} mm and dE {sp['dE']} eV maximise the expected score under a uniform prior; 68 % intervals on the curve: "
        f"Cc {g(sp['Cc_posterior_16_50_84'][0], 3)} to {g(sp['Cc_posterior_16_50_84'][2], 3)} mm, dE {g(sp['dE_posterior_16_50_84'][0], 2)} to "
        f"{g(sp['dE_posterior_16_50_84'][2], 3)} eV.", dict(tab="calib"), f"{REPO37}#what-the-data-cannot-tell-said-before-fitting")
    d = K["deviance_per_px"]
    add("C:fit", "calibration (3.7)", f"Challenge 3.7 fit by simulation, pixel by pixel: Poisson deviance per pixel {g(d['tem'], 4)} for the focal series, "
        f"{g(d['stem'], 4)} for the HAADF image and {g(d['diffraction'], 3)} for the diffraction pattern (pure noise gives about 1).", dict(tab="calib"))
    c = K["cache"]
    one, fr = c["one_process"], c["fresh_process"]
    add("C:cache", "calibration (3.7)", "The cache trap found by the 3.7 entry: TEM-view caches projected potentials under a key that rounds the pixel "
        "size to 1e-4 Å, so in one session the same settings can give a different image depending on what was simulated before. In the "
        f"demonstration the misfit at the same settings differs by up to {max(abs(a - b) for a, b in zip(one, fr)):.0f} in deviance between one "
        "long-lived process and fresh ones; with a fresh process for every magnification the minimum is at the true value.", dict(tab="calib"),
        f"{REPO37}#a-trap-in-the-twin-found-by-our-own-synthetic-test")
    syn, syn1 = K["synthetic"], K.get("synthetic_v1") or []
    ident = [k for k in K["profile"] if k not in ("Cc", "dE")]
    mean9 = lambda rows: sum(sum(r["per"][k] for k in ident) / len(ident) for r in rows) / len(rows)
    add("C:synthetic", "calibration (3.7)", f"Challenge 3.7 on {len(syn)} synthetic instruments with known answers, scored by the organisers' scorer: "
        f"totals {[r['total'] for r in syn]}; the nine identifiable parameters average {mean9(syn):.1f}"
        + (f" ({mean9(syn1):.1f} with the first version, before the cache trap was found)" if syn1 else "") + ".", dict(tab="calib"))
    tb = K["trackb"]
    add("C:trackb", "calibration (3.7)", f"Challenge 3.7 track B, real data: a HAADF video of Si-doped graphene from a Nion UltraSTEM 200 at 100 kV "
        f"({tb['frames']} frames, the organisers' challenge 2.2 data): graphene's bonds give a pixel of "
        f"{g(tb['pixel_A'], 4)} Å, a field of {g(tb['field_nm'], 3)} nm rather than the 16 nm label; scan aspect {g(tb['scanAspect']['mean'], 4)} ± "
        f"{g(tb['scanAspect']['sd'], 2)} and shear {g(tb['scanShear']['mean'], 3)} ± {g(tb['scanShear']['sd'], 2)} degrees from frame to frame; "
        f"carbon column FWHM {g(tb['fwhm_real'], 3)} Å, while TEM-view's is at least {g(min(tb['fwhm_twin'].values()), 3)} Å; Si/C Z exponent "
        f"{g(tb['z_real']['mean'], 3)} ± {g(tb['z_real']['sd'], 1)} ({tb['n_si']} Si atoms), TEM-view {g(tb['z_twin_smallest_source'][1], 3)} to "
        f"{g(tb['z_twin_smallest_source'][0], 3)} at its smallest source size.", dict(tab="calib"), f"{REPO37}#track-b-on-real-data-the-organisers-own-graphene-video")
    for name, r in K["crossexam"].items():
        w = r["rows"]
        add(f"C:{name}", "calibration (3.7)", f"Challenge 3.7 cross-examination: data made by {r['reality']}, calibrated with TEM-view as shipped: focal spread "
            f"{g(w['focal_spread_A']['fitted'], 4)} Å against a true {g(w['focal_spread_A']['truth'], 4)} Å "
            f"({w['focal_spread_A']['fitted'] / w['focal_spread_A']['truth']:.2f} times the truth); convTEM {g(w['convTEM']['fitted'], 3)} "
            f"against {g(w['convTEM']['truth'], 3)} mrad; source size {g(w['sourceSize']['fitted'], 4)} against {g(w['sourceSize']['truth'], 4)} Å; "
            f"deviance per pixel TEM {g(r['deviance_per_px']['tem'], 3)}, STEM {g(r['deviance_per_px']['stem'], 3)}.", dict(tab="calib"))

    ids = [e["id"] for e in E]
    assert len(ids) == len(set(ids)), "duplicate ids in the record"
    add("C:crossexam_lesson", "calibration (3.7)", "Calibrating a real microscope with TEM-view as shipped, as the 3.7 cross-examination shows: "
        "trust the geometry, not the coherence. The geometry (camera length, ellipticity, magnification, scan distortion) comes back within "
        "2 % of the challenge tolerance. The focal spread comes out far too large and the illumination angle far too small, both because of "
        "finding 01 (atoms gain weight). The STEM source size comes out too large because the twin's probe ignores chromatic blur (finding "
        "04). A deviance per pixel well above 1 on data of known noise is the warning sign. On real data (track B, graphene) the lattice "
        "fixes the scale and the scan distortion, but TEM-view cannot match the microscope's sharpness or its Si/C contrast at any setting.",
        dict(tab="calib"), f"{REPO37}#cross-examination-what-a-calibration-with-this-twin-gets-wrong-track-b-by-simulation")

    out = dict(entries=E)
    head = "/* Built by scripts/make_record.py from data.js and calib-data.js. Do not edit by hand. */\n"
    return {COURT / "record.js": head + "window.RECORD = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n",
            ROOT / "proxy" / "lib" / "record.js": head + "export default " + json.dumps(out, ensure_ascii=False, indent=0) + ";\n"}, E


def main():
    files, E = build()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"{len(E)} entries, {sum(len(e['text']) for e in E)} characters of text; wrote docs/court/record.js and proxy/lib/record.js")


if __name__ == "__main__":
    main()
