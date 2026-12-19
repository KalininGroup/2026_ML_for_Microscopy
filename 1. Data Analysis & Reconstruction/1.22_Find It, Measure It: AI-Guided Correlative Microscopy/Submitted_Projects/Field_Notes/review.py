"""Reconstruct held synthetic fields, replay recorded choices and recompute the baseline."""
from pathlib import Path
import argparse, hashlib, json, os, re, sys

ROOT = Path(__file__).resolve().parent
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "code"))
sys.dont_write_bytecode = True
import common
import generate
import visible
from reveal import aligned_patch, opportunity
from ranking import score_survey
from common import np

SIZES = {"exam": 128, "route": 32}
LABELS = {
    "exam": {"guided": "Three principles", "plain": "Task only", "multiscale": "Multiscale"},
    "route": {"plain": "Reserved", "repeat": "After first visit", "guided": "After two visits", "multiscale": "Multiscale"},
}
PROPERTIES = ("tile", "status", "success", "target", "cu_fraction", "true_sq_um",
              "shared_coverage", "max_offset_um", "trace_sq_um", "retrace_sq_um")

def require(value, message):
    if not value:
        raise ValueError(message)

def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "Repeated JSON key")
    return d

def packed(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()

def fingerprint(value):
    return hashlib.sha256(packed(value)).hexdigest()

def load(batch):
    names = [f"F{i:03d}" for i in range(1, SIZES[batch] + 1)]
    def get(part):
        src = ROOT / "inputs" / f"{batch}-{part}.json"
        x = json.loads(src.read_bytes(), object_pairs_hook=unique)
        require(list(x) == names, f"Different field list in {src.name}")
        return x
    return [(k, *v) for k, v in zip(names, zip(get("streams").values(), get("choices").values(), get("checks").values()))]

def observe(row):
    fid, source, choices, hashes = row
    seeds = source["pcg64"]
    require(source["regime"] in common.CONDITIONS, "Unrecognized regime")
    require(len(seeds) == 7 and len(set(seeds)) == 7 and all(
        isinstance(k, str) and re.fullmatch("[0-9a-f]{32}", k) for k in seeds), "Invalid stream list")
    survey, sealed = generate.scene(source["regime"], [common.rng(k) for k in seeds[:6]])
    rows = visible.summaries(survey)
    require(fingerprint(rows) == hashes["survey"], f"{fid} survey changed")
    return rows, survey, sealed

def validate(batch, choices, eligible):
    require(set(choices) == set(LABELS[batch]) - {"multiscale"}, "Unexpected method names")
    for name, ids in choices.items():
        require(type(ids) is list and len(ids) == 3, "Three slots are required")
        used = [i for i in ids if i is not None]
        require(all(type(i) is int and i in eligible for i in used), "Site is not eligible")
        require(len(used) == len(set(used)), "Repeated site")
        require(used == ids[:len(used)], "Empty slots go last")
    if batch == "route":
        require(choices["plain"][:1] == choices["repeat"][:1], "First visit was replaced")
        require(choices["repeat"][:2] == choices["guided"][:2], "Spent visit was replaced")

def receipts(sealed, choices):
    result = []
    for arm, position in [("plain", 0), ("repeat", 1)]:
        k = choices[arm][position]
        if k is None:
            result.append({"site": None})
            continue
        # Only the two returns from the visited window enter the diagnostic.
        pair = sealed["afm"][(slice(None), *visible.region(k))].copy()
        result.append(dict(site=k, **visible.readback(pair)))
    return result

def evaluate(batch, row):
    fid, source, choices, hashes = row
    rows, inputs, reference = observe(row)
    eligible = set(r[0] for r in rows)
    validate(batch, choices, eligible)
    require(fingerprint(choices) == hashes["decisions"], f"{fid} route changed")
    ranking = score_survey(inputs, source["pcg64"][-1], "scale_consensus")
    require(eligible == set(ranking["common_eligible"]), f"{fid} eligibility changed")
    orders = dict(choices, multiscale=ranking["methods"]["candidate"]["slots"])
    actual = []
    if batch == "route":
        actual = receipts(reference, choices)
        require(fingerprint(actual) == hashes["observations"], f"{fid} return observations changed")
    boxes = {a["tile"]: a for a in ranking["original"]["tiles"] if a["tile"] in eligible}
    grades = {k: opportunity(b, reference) for k,b in boxes.items()}
    feasible = sorted(k for k, record in grades.items() if record["success"])
    target = sorted(k for k, record in grades.items() if record["target"])
    capacity = min(3, len(feasible))
    require(fingerprint([len(eligible), capacity, feasible]) == hashes["capacity"], f"{fid} opportunity list changed")
    def score(order):
        visits = [({k:grades[site][k] for k in PROPERTIES} if site is not None else
                   {"tile":None, "success":0, "status":"empty"}) for site in order]
        return dict(slots=order, n=sum(t["success"] for t in visits), outcomes=visits)
    outcomes = {name: score(plan) for name,plan in orders.items()}
    require(fingerprint(outcomes) == hashes["visits"], f"{fid} measurement comparison changed")
    return dict(field=fid, eligible=len(eligible), targets=target, feasible=feasible,
                capacity=capacity, methods=outcomes, observations=actual), grades, boxes, reference

def overlap(box, reference):
    first, second = [aligned_patch(s, off, box) for s,off in zip(reference["afm"], reference["offsets_xy"])]
    return np.isfinite(first) & np.isfinite(second)

def describe(batch, row, show_masks):
    result, grades, boxes, reference = evaluate(batch, row)
    print(f"{batch} / {row[0]}   {result['eligible']} eligible sites, {len(result['targets'])} material targets")
    print("After review, sites that pass all checks", result["feasible"])
    used = []
    for arm, name in LABELS[batch].items():
        score = result["methods"][arm]
        print(f"{name:20}  {score['slots']}    {score['n']} confirmed")
        used += score["slots"]
    if batch == "route":
        print("The first two plans reserve future visits. Revised plans keep all spent visits.")
        for p in result["observations"]:
            if p["site"] is not None:
                print(f"Site {p['site']} at decision time. Trace {p['trace']}, retrace {p['retrace']}. "
                      f"Conditional shared area {p['lo']} to {p['hi']} pixels.")
    print("\nAfter reveal. Offsets in nm. Sq is plane-levelled reference roughness.")
    print("site    Cu %     Sq nm   offset   common/256   first outcome")
    ids = [k for k in dict.fromkeys(used + result["feasible"]) if k is not None]
    masks = {}
    for k in ids:
        v = grades[k]
        masks[k] = overlap(boxes[k], reference)
        n = int(masks[k].sum())
        require(n == round(256*v["shared_coverage"]), "Wrong aligned mask")
        print(f"{k:4}   {100*v['cu_fraction']:6.2f}   {1000*v['true_sq_um']:7.2f}  "
              f"{1000*v['max_offset_um']:7.1f}   {n:6}       {v['status']}")
    if show_masks:
        print("\n# is shared by both returns after alignment. A dot is missing.")
        for p in range(0, len(ids), 5):
            group = ids[p:p+5]
            print("  ".join(f"{'site '+str(k):16}" for k in group))
            for y in range(16):
                print("  ".join("".join("#" if value else "." for value in masks[k][y]) for k in group))

def all_rows(batch):
    data = [evaluate(batch, row)[0] for row in load(batch)]
    totals = {}
    for method in LABELS[batch]:
        plans = [r["methods"][method] for r in data]
        totals[method] = dict(prefix=[sum(any(t["success"] for t in p["outcomes"][:i]) for p in plans) for i in (1,2,3)],
                              visits=sum(p["n"] for p in plans),
                              spent=sum(s is not None for p in plans for s in p["slots"]))
    missed = {r["field"]:sum(t.get("target",0) for t in r["methods"]["guided"]["outcomes"]) for r in data
              if r["capacity"] and not r["methods"]["guided"]["n"]}
    switch = {r["field"]:r["methods"]["guided"]["n"] - r["methods"]["plain"]["n"] for r in data
              if r["methods"]["guided"]["n"] != r["methods"]["plain"]["n"]}
    return dict(fields=len(data),eligible=sum(r["eligible"] for r in data),no_target=sum(not r["targets"] for r in data),
                blocked=sum(bool(r["targets"]) and not r["capacity"] for r in data),
                reachable=sum(r["capacity"] > 0 for r in data),ceiling=sum(r["capacity"] for r in data),
                totals=totals,missed_target_counts=missed,changes_from_plain=switch,
                guided_vs_multiscale_different_coverage=[r["field"] for r in data
                    if bool(r["methods"]["guided"]["n"]) != bool(r["methods"]["multiscale"]["n"])],
                paired_readbacks=sum(len(r["observations"]) for r in data))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",choices=list(SIZES),default="exam")
    parser.add_argument("--field",default="F012")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--survey",action="store_true",help="Show only the survey table from one historical field.")
    actions.add_argument("--masks",action="store_true",help="Draw the aligned common area with text characters.")
    actions.add_argument("--all",action="store_true",help="Reconstruct the 128 fixed fields and the 32 route fields.")
    args = parser.parse_args()
    if args.all:
        print(json.dumps({b:all_rows(b) for b in SIZES},indent=2))
        return
    row = next((r for r in load(args.batch) if r[0]==args.field), None)
    require(row is not None, "Use a listed field ID in this study")
    if args.survey:
        print(visible.card(row[0], observe(row)[0]),end="")
    else:
        describe(args.batch,row,args.masks)

if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise SystemExit("Review stopped. " + str(error))
