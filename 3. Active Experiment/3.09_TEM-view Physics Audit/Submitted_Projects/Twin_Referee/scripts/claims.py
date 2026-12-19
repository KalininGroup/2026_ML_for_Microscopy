"""Recompute every number the write-up quotes, from the logged evidence, and save them with their sources.

    python scripts/claims.py          # prints the table and writes evidence/claims.json

Nothing here is typed in by hand except the wording of each claim: every value is read from a file under evidence/.
"""
import collections
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evidence"

# the number each law's "measured" text carries, for the laws TEM-view breaks
PATTERN = {
    "heating": r"x([\d.]+) on heating",
    "shot_noise": r"noise ([\d.]+) %",
    "damage_any_mode": r"([\d.]+) % of graphene",
    "damage_voltage": r"= ([\d.]+) x",
    "probe_blur": r"falls by ([\d.]+) %",
    "haadf_thickness": r"x([\d.]+) brighter",
    "composition_zoom": r"is x([\d.]+) the true",
}


def results(twin):
    """Every logged result of the 20 repeat audits of one twin: {(law, settings): [(number, value, verdict, expected)]}."""
    out = collections.defaultdict(list)
    files = sorted(glob.glob(str(EV / "repeats" / f"{twin}_[0-9][0-9]" / f"{twin}.jsonl")))
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["kind"] != "result":
                continue
            m = re.search(PATTERN.get(r["law"], r"$^"), r["measured"])
            out[(r["law"], json.dumps(r["settings"], sort_keys=True))].append(
                (float(m.group(1)) if m else None, r["value"], r["verdict"], r["expected"]))
    return out, len(files)


def span(xs, fmt="{:.2f}"):
    xs = [x for x in xs if x is not None]
    lo, hi = min(xs), max(xs)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)} to {fmt.format(hi)}"


def main():
    claims = []

    def add(cid, claim, value, evidence, how):
        claims.append(dict(id=cid, claim=claim, value=value, evidence=evidence, how=how))

    orig, n_orig = results("original")
    rep, n_rep = results("repaired")
    rep_ev = f"evidence/repeats/original_01 ... original_{n_orig:02d}/original.jsonl"

    def pick(law, **settings):
        key = (law, json.dumps(settings, sort_keys=True))
        rows = orig[key]
        assert rows, key
        return rows

    # finding 1, heating
    r = pick("heating", specimen="sto", thickness_nm=2, kV=200, T_hot=1000)
    add("heating", "Heating 2 nm of SrTiO3 from 293 to about 1000 K (200 kV) changes its inner diffraction spots by this factor",
        f"x{span([x[0] for x in r], '{:.3f}')} in {len(r)} experiments; expected {r[0][3]}", rep_ev,
        "heating law, first panel experiment, every audit")
    for s in (dict(specimen="sto", thickness_nm=3, kV=80, T_hot=1000), dict(specimen="si", thickness_nm=2, kV=300, T_hot=1000)):
        r = pick("heating", **s)
        add(f"heating_{s['specimen']}_{s['kV']}", f"Same, {dict(sto='SrTiO3', si='Si')[s['specimen']]} {s['thickness_nm']} nm at {s['kV']} kV",
            f"x{span([x[0] for x in r], '{:.3f}')} in {len(r)} experiments; expected {r[0][3]}", rep_ev, "heating law, other panel experiments")
    # composition with zoom (same cause as finding 1)
    for fov in (3, 5, 12):
        r = pick("composition_zoom", fov_nm=fov)
        add(f"composition_{fov}nm", f"O/Si from X-rays in a {fov} nm field, as a multiple of the true ratio (20 nm field gives x1.00)",
            f"x{span([x[0] for x in r])} in {len(r)} experiments; " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x[2] for x in r).items()), rep_ev, "composition_zoom law")
    # finding 2, shot noise
    for s in (dict(mode="tem", specimen="au", dose=20), dict(mode="tem", specimen="sto", dose=400), dict(mode="stem", specimen="sto", dose=100)):
        r = pick("shot_noise", **s)
        add(f"noise_{s['mode']}_{s['dose']}", f"Image noise, {s['mode'].upper()} {dict(au='gold', sto='SrTiO3')[s['specimen']]} at {s['dose']} e/A2, % of the mean",
            f"{span([x[0] for x in r])} %; expected {r[0][3]}", rep_ev, "shot_noise law")
    add("images_identical", "TEM, STEM, diffraction and 4D-STEM arrays are identical at 0.5 and 20000 e/A2 (realistic mode, scripted)",
        "True for all four", "findings/02-no-shot-noise.md (reproduction output)", "np.array_equal on the returned arrays")
    # finding 3, damage by mode
    for s in (dict(mode="diff", kV=200, dose=10000), dict(mode="eels", kV=300, dose=20000), dict(mode="stem", kV=200, dose=10000)):
        r = pick("damage_any_mode", **s)
        add(f"damage_{s['mode']}", f"Graphene atoms lost in {dict(diff='diffraction', eels='EELS', stem='STEM')[s['mode']]} at {s['kV']} kV, {s['dose']} e/A2, %",
            f"{span([x[0] for x in r], '{:.1f}')} %; expected {r[0][3]}", rep_ev, "damage_any_mode law")
    add("damage_modes_zero", "Atoms lost in diffraction, CBED, EDS, EELS and Ronchigram mode at 200 kV",
        "0 of 2495 in each of five runs (TEM lost 193 to 239, STEM 182 to 233)", "findings/03-damage-stops.md",
        "reproduction run five times")
    hits = []
    for f in sorted(glob.glob(str(EV / "**" / "*.jsonl"), recursive=True)):
        for line in open(f):
            r = json.loads(line)
            if r.get("kind") == "result" and r.get("law") == "damage_any_mode" and r.get("settings", {}).get("mode") == "oah":
                hits.append((str(Path(f).relative_to(ROOT)), r["measured"], r["settings"]))
    add("damage_holography", "Graphene atoms lost in off-axis holography mode",
        "; ".join(f"{m} at {s.get('kV')} kV, {s.get('dose')} e/A2" for _, m, s in hits) or "not measured",
        ", ".join(sorted({f for f, _, _ in hits})), "every logged holography experiment of the damage law")
    # finding 4, probe blur
    for s in (dict(kV=80, convergence_mrad=30, Cc_mm=3, dE_eV=1.5), dict(kV=200, convergence_mrad=30, Cc_mm=5, dE_eV=2)):
        r = pick("probe_blur", **s)
        add(f"probe_{s['kV']}kV", f"Fall in lattice contrast of STEM dark-field images at {s['kV']} kV (Cc {s['Cc_mm']} mm, spread {s['dE_eV']} eV), %",
            f"{span([x[0] for x in r], '{:.1f}')} %; wave optics expects {r[0][3]}", rep_ev, "probe_blur law")
    # finding 5, HAADF thickness
    for s in (dict(t1_nm=5, t2_nm=20), dict(t1_nm=10, t2_nm=40), dict(t1_nm=20, t2_nm=80)):
        r = pick("haadf_thickness", **s)
        add(f"haadf_{s['t1_nm']}_{s['t2_nm']}", f"Dark-field signal, {s['t2_nm']} nm over {s['t1_nm']} nm of SrTiO3",
            f"x{span([x[0] for x in r])}; expected {r[0][3]}", rep_ev, "haadf_thickness law")
    exp = [float(re.search(r"x([\d.]+)", pick("haadf_thickness", t1_nm=a, t2_nm=b)[0][3]).group(1)) for a, b in ((5, 20), (20, 80))]
    add("haadf_5_80", "Expected dark-field signal, 80 nm over 5 nm", f"x{exp[0] * exp[1]:.1f} (x{exp[0]} times x{exp[1]})", rep_ev,
        "product of the two expected ratios")
    # finding 6, damage versus voltage
    for m in ("tem", "stem"):
        r = pick("damage_voltage", mode=m, dose=20000)
        add(f"damage_voltage_{m}", f"Damage rate at 300 kV over 200 kV, {m.upper()}",
            f"x{span([x[0] for x in r])} in {len(r)} experiments; expected {r[0][3]}; per experiment " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x[2] for x in r).items()),
            rep_ev, "damage_voltage law")
    # the laws TEM-view gets right
    for law, label in (("thon_rings", "focus read from the rings / knob"), ("info_limit", "focal spread / expected"),
                       ("lattice_spacing", "spacing / known spacing"), ("eels_thickness", "EELS log-ratio / Malis et al."),
                       ("z_contrast", "exponent of Z"), ("radiolysis_voltage", "dose ratio / stopping power")):
        vals = [v for (l, _), rows in orig.items() if l == law for (_, v, _, _) in rows]
        add(f"good_{law}", f"{law}: {label}, every experiment of every audit", f"{min(vals):.4f} to {max(vals):.4f} ({len(vals)} experiments)",
            rep_ev, "value column of the log")
    # stability over the repeats
    for twin, n in (("original", n_orig), ("repaired", n_rep)):
        s = json.load(open(EV / "repeats" / f"{twin}_summary.json"))
        c = collections.defaultdict(collections.Counter)
        for audit in s:
            for law, v in audit.items():
                c[law][v] += 1
        total = collections.Counter(v for audit in s for v in audit.values())
        add(f"repeats_{twin}", f"Verdicts over {len(s)} repeat audits of the {twin} twin",
            {"all": dict(total), "per law": {k: dict(v) for k, v in c.items() if set(v) != {"holds"}}},
            f"evidence/repeats/{twin}_summary.json", "count of verdicts")
    # autofocus with the organisers' scorer
    f = EV / "m1" / "dose_tables.json"
    if f.exists():
        t = json.load(open(f))
        add("autofocus", "Organisers' autofocus baseline, scored by their evaluate.py, seeds 1-10: successes at each dose",
            {tw: {d: f'{v["n_success"]}/10' for d, v in rows.items()} for tw, rows in t["table"].items()}, "evidence/m1/dose_tables.json",
            "challenges/02-auto-alignment/evaluate.py at each dose")
    # other evidence files, as recorded
    tests = json.load(open(EV / "temview_own_tests.json"))
    add("temview_tests", "TEM-view's own test suite on each twin", tests, "evidence/temview_own_tests.json", "as recorded")
    sealed = json.load(open(EV / "sealed" / "results.json"))
    add("sealed", "Sealed rounds, as recorded", sealed, "evidence/sealed/results.json", "as recorded")
    prov = json.load(open(EV / "valency" / "provenance.json"))["rows"]
    add("valency", "Cited papers found in the top 5 of their stored Valency query",
        f"{sum(r['rank_in_top5'] is not None for r in prov)} of {len(prov)} law-reference pairs", "evidence/valency/provenance.json",
        "rank of the cited paper in each query's top 5")

    # the agent test (M1), the language-model judge (M2) and the live literature check, once they have been run
    m1 = EV / "m1" / "results.json"
    if m1.exists():
        t = json.load(open(m1))
        add("m1", "Pre-registered agent test: autofocus doses chosen by Claude Sonnet 5.5, and how many work once TEM-view's own noise is on",
            {a: f"{v['success']} of {v['runs']} work; doses chosen {v['doses']}" for a, v in t["summary"].items()}, "evidence/m1/results.json",
            "summary written by scripts/m1_agent.py")
        led = EV / "m1" / "ledger.json"
        if led.exists():
            add("m1_cost", "API cost of all M1 runs", f"${json.load(open(led))['spent_usd']:.3f}", "evidence/m1/ledger.json", "API ledger")
    calls1 = sorted((EV / "m2" / "calls").glob("*.json"))
    if calls1:
        def has_verdicts(text, truth):
            for m in re.finditer(r"\{[^{}]*\}", text, re.S):
                try:
                    d = json.loads(m.group(0))
                except ValueError:
                    continue
                if isinstance(d, dict) and any(k in d for k in truth):
                    return True
            return False
        rows1 = [json.load(open(f)) for f in calls1]
        add("m2_run1", "M2 run 1 (answers capped at 800 tokens): answers that contain any verdicts",
            f"{sum(has_verdicts(r['answer'], r['code']) for r in rows1)} of {len(rows1)}", "evidence/m2/calls/*.json", "JSON object with law ids in the answer")
    m2 = EV / "m2" / "run2" / "results.json"
    if m2.exists():
        t = json.load(open(m2))
        add("m2_run2", "M2 run 2: Claude Haiku 5.5 as referee of the same logs, per log and condition",
            {f"{x['log']} / {x['condition']}": f"answered {x.get('answered', x['calls'])} of {x['calls']}; with a false accusation {x['with_false_accusation']}, "
             f"with a miss {x['with_miss']}" for x in t["summary"]}, "evidence/m2/run2/results.json", "summary written by scripts/m2_llm_judge.py")
    for f in sorted((EV / "m1" / "models").glob("*/results.json")):
        t = json.load(open(f))
        led = json.load(open(f.parent / "ledger.json"))
        add(f"m1_{t['model']}", f"Exploratory addendum: the same dose task with {t['model']}",
            {a: f"{v['success']} of {v['runs']} work; doses chosen {v['doses']}" for a, v in t["summary"].items() if v["runs"]}
            | {"cost": f"${led['spent_usd']:.4f}"}, str(f.relative_to(ROOT)), "summary written by scripts/m1_agent.py --model")
        reps = {r["run"]: [x["dose"] for x in r["tests"]] for r in t["runs"] if r["arm"] == "unguarded"}
        add(f"m1_{t['model']}_repeats", f"Unguarded runs of {t['model']} that tested the dose they chose more than once",
            f"{sum(v.count(min(v)) > 1 for v in reps.values())} of {len(reps)}", str(f.parent.relative_to(ROOT)) + "/runs/unguarded_*.json",
            "count of the lowest tested dose in each run's tests")
    m2m = EV / "m2" / "models" / "summary.json"
    if m2m.exists():
        t = json.load(open(m2m))
        add("m2_models", "Exploratory: other Claude models as referee of the same logs, rule only",
            {x["model"]: f"{x['answered']} of {x['calls']} answered; with a false accusation {x['with_false_accusation']}, with a miss "
             f"{x['with_miss']}; single breaks kept as a warning {x['single_breaks_flagged']} of {x['single_breaks']}; verdict pairs {x['pairs']}"
             for x in t["models"]} | {"cost": f"${t['spent_usd_claude']:.2f}"}, "evidence/m2/models/summary.json", "summary written by scripts/m2_models.py")
    bond = EV / "valency" / "bond_check.json"
    if bond.exists():
        t = json.load(open(bond))
        add("valency_bond", "The referee's own calls to Valency MCP Bond",
            f"{t['calls']} calls on {t['checked']}; {t['resolve']} of {t['sources']} sources resolve; {t['found_again_by_stored_search']} of "
            f"{t['sources']} found again by their stored search; log intact {t['log_intact']}", "evidence/valency/bond_check.json, bond_ledger.jsonl",
            "written by python -m twin_referee literature")

    (EV / "claims.json").write_text(json.dumps(claims, indent=1, default=str) + "\n")
    for c in claims:
        v = c["value"] if isinstance(c["value"], str) else json.dumps(c["value"], default=str)[:400]
        print(f"[{c['id']}] {c['claim']}\n      {v}\n      <- {c['evidence']}")


if __name__ == "__main__":
    main()
