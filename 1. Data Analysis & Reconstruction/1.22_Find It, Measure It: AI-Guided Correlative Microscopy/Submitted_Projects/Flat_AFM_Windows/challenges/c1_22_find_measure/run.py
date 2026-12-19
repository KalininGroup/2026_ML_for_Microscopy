"""Find, name, and plan the slow measurements of one field, one sample, or all.

    python run.py                                   three samples, pictures and tables in outputs/1.22/objects/
    python run.py --sample polymer --minutes 10     less microscope time
    python run.py --explore                         also the earlier plan, AFM where the name of an object is least sure
    python run.py --sample brass --ask "Find Cu-rich regions with notable surface relief and recommend where to measure roughness"

The first run prepares the fields from the sponsor's files (fields.py); if these are missing, it asks for the download link (fetch.py).
"""

import argparse, json, os, pathlib, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, str(HERE))
from stage import PACK, SAMPLES, Stage  # first: from here on the stage logs every slow file that is opened without it
import numpy as np
import ask, describe, draw, find, flat, height, learn, plan

ASK = {
    "brass": [
        "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
        "Find flat Zn-rich areas and recommend where to measure roughness",
    ],
    "polymer_fine": ["Find the large holes and recommend where to measure depth", "Find carbon-rich regions"],
    "polymer_broad": ["Find the low areas and recommend where to measure depth", "Find holes deeper than 100 nm"],
    "wire_60um": [
        "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
        "Find flat Nb-rich areas and recommend where to measure roughness",
        "Find tantalum-rich particles",
    ],
    "wire_700um": ["Find aluminium particles", "Find iron-rich inclusions"],
}


def field(name, out, a):
    t = time.time()
    out.mkdir(parents=True, exist_ok=True)
    s = Stage(name, log=str(out / f"{name}.jsonl"))
    d = find.load(s, eds=not a.no_eds)
    d["hown"] = height.own_height(d["q"], s.px, name) if d["q"] else None
    O, X = find.objects(d, network=not a.no_network)
    describe.describe(O, d, X)
    learn.priors(O, X, d)
    P = plan.Planner(s, O, X, d, minutes=a.minutes, stop=not a.no_stop, temper=a.temper)  # names the objects; plans only with --explore
    F = flat.Flat(s, O, X, d).run()  # the default plan: flat places, one per material
    P.flat = F
    first = P.table()
    if a.explore:
        P.run()
    else:  # no measurement of the earlier plan; its closing steps still give heights, costs and the wishes for other instruments
        P.run(max_steps=0)
        P.reason = "earlier plan not run (add --explore)"
    P.geom = P.geometry()
    P.report()
    without = None
    if X["solid"]:  # what would be found without the element maps
        O2, X2 = find.objects(dict(d, eds={}), network=not a.no_network)
        describe.describe(O2, dict(d, eds={}), X2)
        learn.priors(O2, X2, dict(d, eds={}))
        learn.update(O2, learn.alike(O2), a.temper or 1.0)
        without = {}
        for o in O2:
            without[o["cls"]] = without.get(o["cls"], 0) + 1
    T = P.table()
    R = [ask.answer(q, P) for q in (a.ask or ASK.get(name, []))]
    import tifffile

    tifffile.imwrite(out / f"{name}_labels.tif", P.labels().astype("u2"), compression="zlib")
    count = {}
    for o in T:
        count.setdefault(o["cls"], [0, 0.0])
        count[o["cls"]][0] += 1
        count[o["cls"]][1] += o["p"]
    json.dump(
        dict(
            field=name,
            finder=X["notes"],
            solid=X["solid"],
            counts={k: dict(n=n, mean_p=round(p / n, 2)) for k, (n, p) in count.items()},
            found_without_eds=without,
            stopped=P.reason,
            afm=dict(
                measurements=len(P.steps),
                area_um2=round(s.area_um2, 1),
                minutes=round(P.time / 60, 1),
                share_of_field=round(s.area_um2 / (s.size[0] * s.size[1]), 4),
            ),
            cost=P.costs,
            verdicts=P.table_v,
            height=P.height_factor,
            geometry=P.geom,
            softness_of_islands=P.soft,
            not_seen_by_fast_images=P.unseen(),
            learnt_from_own_windows=dict(exponent=P.temper, island_or_bit_cut=P.cut, readings=len(P.readings)),
            contrast=[
                dict(id=i + 1, cls=o["cls"], contrast=v, evidence=e)
                for i, o in enumerate(P.everything())
                if o["kind"] in ("small", "grain", "body", "void") and not o.get("blank")
                for v, e in [P.contrast(o)]
            ],
            empty_places=P.seen_empty,
            steps=P.steps,
            wishes=P.wishes,
            flat_plan=F.result(),
            requests=R,
            objects=T,
            before_measuring=[dict(id=o["id"], cls=o["cls"], p=o["p"]) for o in first],
        ),
        open(out / f"{name}.json", "w"),
        indent=1,
        default=lambda v: v.item() if hasattr(v, "item") else str(v),
    )
    print(
        f"{name}: {len(T)} objects {({k: v[0] for k, v in count.items()})}; AFM {len(P.steps)} windows, {s.area_um2:.1f} um2, {P.time:.0f} s, stopped: {P.reason}; {time.time() - t:.0f} s",
        flush=True,
    )
    fr = F.result()
    print(
        f"   flat plan: {fr['flat_windows']} flat windows, {fr['measured']} measured ({fr['time_s']} s);",
        "; ".join(f"{k}: {v['roughness_nm']} nm, {v['verdict']}" for k, v in fr["materials"].items()),
        flush=True,
    )
    if a.explore:
      print(
        "   cost:",
        P.costs["advice"],
        f"EDS maps {P.eds_s} s" if P.eds_s else "",
        "| BSD height explained:",
        P.geom["explained_as_saved"],
        P.geom["explained_with_factor"],
      )
    if getattr(P, "renamed", None):
        print("   dark grains renamed to pore (old name, brightness over copper, um2):", P.renamed)
    if without:
        print("   without EDS:", without)
    for r in R:
        print("   ?", r["request"], "->", r["answer"], flush=True)
    return P, R


def flat_picture(F, path):
    names = {"brass": "Brass", "polymer_fine": "Film, fine area", "polymer_broad": "Film, broad area", "wire_60um": "Wire, 60 µm", "wire_700um": "Wire, 700 µm"}
    flat.picture([(names[n], P.d["I"], P.s.size, P.flat) for n, P, R in F], path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="all")
    p.add_argument("--minutes", type=float, default=20, help="microscope time per field, scan and approach")
    p.add_argument("--ask", action="append")
    p.add_argument("--out", default=os.path.join(os.environ.get("QD_OUT", "outputs/1.22"), "objects"))
    p.add_argument("--no-eds", action="store_true")
    p.add_argument("--no-network", action="store_true")
    p.add_argument("--no-stop", action="store_true", help="use all the time, also when every family is confirmed")
    p.add_argument("--temper", type=float, default=None, help="exponent on the votes")
    p.add_argument("--explore", action="store_true", help="also the earlier plan: AFM first where the name of an object is least sure (relief, holes, bits)")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    if not os.path.exists(os.path.join(PACK, "fields.json")):
        if not os.path.isdir(os.path.join(os.environ.get("QD_DATA", "data/1.22"), "brass")):
            if subprocess.run([sys.executable, str(HERE / "fetch.py")]).returncode:
                sys.exit(1)
        subprocess.run([sys.executable, str(HERE / "fields.py")], check=True)
    for k, names in SAMPLES.items():
        use = [n for n in names if a.sample in ("all", k, n)]
        if use:
            F = [(n, *field(n, out, a)) for n in use]
            flat_picture(F, out / f"{k}_flat.png")
            if not a.explore:
                continue
            draw.sample(k, F, out / f"{k}.png")
            draw.sample(k, F, out / f"{k}_readme.png", words=False)
            draw.evidence(k, F, out / f"{k}_evidence.png")
            draw.windows(F, out)
