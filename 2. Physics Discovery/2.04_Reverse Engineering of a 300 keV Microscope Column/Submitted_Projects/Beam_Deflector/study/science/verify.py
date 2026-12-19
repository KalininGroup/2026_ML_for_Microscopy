"""Verify released aggregate identities and derived tables. Python 3.10+ standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SRC = DATA / "source"


def require(value, explanation):
    if not value:
        raise ValueError(explanation)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def source(filename):
    return read_csv(SRC / filename)


def select(rows, **kwargs):
    found = [r for r in rows if all(r[key] == value for key, value in kwargs.items())]
    require(len(found) == 1, f"Expected one entry for {kwargs}, found {len(found)}")
    return found[0]


def close(a, b, tol=3e-12):
    require(math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), f"Mismatch {a} vs {b}")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    require(hash_file(DATA/"sources.csv")=="16f8015fb383e62d7d6aa5f55aaa3821fa5865dbc7385cdc4d571d31f6951cfe","Changed source ledger")
    require(hash_file(DATA/"reported.csv")=="91fc5fa50374c3808b37a1a7cc310bca428030e74e86712634c4e51734d24813","Changed source ledger")
    records = read_csv(DATA / "sources.csv")
    listed = {record["local_file"] for record in records}
    require(len(records) == len(listed) == 16, "Aggregate input count changed")
    for row in records:
        path = DATA / row["local_file"]
        require(path.resolve().is_relative_to(DATA), "Unexpected aggregate location")
        require(hash_file(path) == row["sha256"], f"Changed aggregate {path.name}")
    return len(records)


def table_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def combine():
    reported = read_csv(DATA / "reported.csv")
    precision = read_csv(DATA / "precision.csv")
    comparisons, contrasts = [], []
    metric_map = {"total":"score", "z_mm":"height_mae_mm"}
    for panel, n in [("first32",32), ("support16",16)]:
        for z in source(panel + ".csv"):
            mask = z.get("stage") == "stress"
            comparisons.append(dict(panel=panel, n=n, conditions="masked" if mask else "natural",
                method=z.get("rule",z.get("method")), score=z["total"], accuracy=z["accuracy"],
                interval=z["interval"], height_mae_mm=z["z_mm"], complete=z["complete"], failed=z["failed"]))
        for z in source(panel + "_paired.csv"):
            if z["metric"] not in metric_map or z.get("trial","learned") != "learned":
                continue
            contrasts.append(dict(panel=panel, n=n, conditions="masked" if z.get("stage")=="stress" else "natural",
                method="learned", control=z["control"], metric=metric_map[z["metric"]], gain=z["gain"],
                low=z["low"], high=z["high"], wins=z["better"], losses=z["worse"]))
    table = source("joint40_paired.csv")
    for method, center in [("original","original"), ("learned","corrected")]:
        values = {r["metric"]:r[center] for r in table}
        raw = select(precision,center=center,family="all",rule="local",rank="raw2")
        failed = select(reported,panel="joint40",key="correction_fallbacks")["value"] if method=="learned" else ""
        comparisons.append(dict(panel="joint40",n=40,conditions="natural",method=method,score=values["total"],
            accuracy=values["accuracy"],interval=values["interval"],height_mae_mm=values["z_mm"],
            complete=raw["hits"],failed=failed))
    for z in table:
        if z["metric"] not in metric_map:
            continue
        losses = ""
        if z["metric"] == "total":
            ties = int(select(reported,panel="joint40",key="score_ties")["value"])
            losses = 40 - int(z["wins"]) - ties
        contrasts.append(dict(panel="joint40",n=40,conditions="natural",method="learned",control="original",
            metric=metric_map[z["metric"]],gain=z["gain"],low=z["low"],high=z["high"],wins=z["wins"],losses=losses))
    return comparisons, contrasts


def audit_comparisons(comparisons, contrasts):
    require(len(comparisons)==28 and len(contrasts)==28, "Expected 28 rows in each derived table")
    for z in comparisons:
        close(z["score"], .6*float(z["accuracy"])+.4*float(z["interval"]))
        cases = z["n"]*(6 if z["conditions"]=="masked" else 1)
        require(0<=int(z["complete"])<=cases, "Wrong all-property denominator")
        require(0<=float(z["score"])<=1 and float(z["height_mae_mm"])>=0, "Score out of range")
    for row in contrasts:
        controls = dict(panel=row["panel"],conditions=row["conditions"])
        a = select(comparisons,**controls,method=row["method"])
        b = select(comparisons,**controls,method=row["control"])
        field = row["metric"]
        sign = -1 if field=="height_mae_mm" else 1
        close(row["gain"], sign*(float(a[field])-float(b[field])))
        require(float(row["low"])<=float(row["gain"])<=float(row["high"]), "Invalid reported endpoints")
        require(int(row["wins"])+int(row["losses"] or 0)<=row["n"],"Counts exceed number of columns")
    # Reconcile millimeters independently with gun-specific normalized means.
    parameters=source("joint40_properties.csv")
    for name,center in [("learned","corrected"),("original","original")]:
        pos = select(parameters,center=center,family="all",rule="local",parameter="gun_deflector.z_mm")
        item = select(comparisons,panel="joint40",method=name)
        close(2*float(pos["mae"]), item["height_mae_mm"])
    a = {x["parameter"]:x["mae"] for x in parameters if x["center"]=="original" and x["family"]=="all" and x["rule"]=="local"}
    b = {x["parameter"]:x["mae"] for x in parameters if x["center"]=="corrected" and x["family"]=="all" and x["rule"]=="local"}
    require(len(a)==52 and a.keys()==b.keys(), "Properties changed")
    changed = {k for k in a if abs(float(a[k])-float(b[k]))>1e-10}
    require(changed=={"gun_deflector.z_mm","gun_deflector.gain_mT_per_unit","gun_deflector.rotation_deg"},
            "Unexpected changes in coordinate means")


def audit_precision():
    rows=read_csv(DATA/"precision.csv")
    counts={z["key"]:float(z["value"]) for z in read_csv(DATA/"reported.csv")}
    coordinates=source("joint40_properties.csv")
    require(len(rows)==72, "Missing interval comparisons")
    for z in rows:
        h,n=int(z["hits"]),40
        size=52 if z["family"]=="all" else 3
        require(0<=h<=n and h*size<=int(z["marginal"])<=n*size-(n-h),"Coverage arithmetic")
        require(0<=int(z["tight_false_cols"])<=int(z["tight_false"])<=int(z["tight"])<=n*size,"Tight counts")
        # Direct inversion check against the lower and upper binomial tail probabilities.
        lo,hi=float(z["lower"]),float(z["upper"])
        if h==0:
            close(lo,0)
        else:
            close(sum(math.comb(n,k)*lo**k*(1-lo)**(n-k) for k in range(h,n+1)),.025)
        if h==n:
            close(hi,1)
        else:
            close(sum(math.comb(n,k)*hi**k*(1-hi)**(n-k) for k in range(h+1)),.025)
        if z["rank"]=="r36":
            props=[v for v in coordinates if all(z[j]==v[j] for j in ("center","family","rule"))]
            require(len(props)==size,"Coordinate count for rank 36")
            close(sum(int(v["hits"]) for v in props),z["marginal"])
            close(math.fsum(float(v["mean"]) for v in props)/len(props),z["mean"])
    def get(rule, rank="r36",family="all",center="corrected"):
        return select(rows,center=center,family=family,rule=rule,rank=rank)
    raw=get("local","raw2")
    gun=get("local","raw2","gun")
    orig=get("local","raw2","all","original")
    old_gun=get("local","raw2","gun","original")
    for key in ("tight","tight_false","marginal"):
        close(int(orig[key])-int(old_gun[key]),int(raw[key])-int(gun[key]))
    close(int(gun["tight"]),counts["tight_gain"]+counts["tight_rotation"]+counts["tight_height"])
    close(int(gun["tight_false"]),counts["false_tight_gain"]+counts["false_tight_rotation"])
    require(counts["corrected_coarse_height"]+counts["corrected_unresolved_height"]==40,"Class counts")
    require(counts["tight_rotation"]==40-counts["correction_fallbacks"],"Rotation claim count")
    close(counts["centered_current"]+counts["paired_current"]+counts["no_added_current"],32)
    close(counts["failed_among_two_views"],counts["calibration_fallbacks"]+counts["correction_fallbacks"])
    old,new=get("old_adaptive"),get("adaptive")
    width=select(source("joint40_widths.csv"),family="all",comparison="all_matched")
    close(old["hits"],new["hits"])
    close(float(old["mean"])-float(new["mean"]),width["gain"])
    close(float(width["gain"])/float(old["mean"]),width["relative"])
    # Only post hoc consequences of aggregate counts and the per-coordinate shape rule.
    def prop(kind,element):
        return select(coordinates,center="corrected",family="all",rule=kind,parameter="gun_deflector."+element)
    def min_scale(element):
        eps=1e-6
        return ((float(get("local")["factor"])-eps)*(float(prop("standardized",element)["mean"])-eps)/
                (float(prop("local",element)["mean"])+eps))
    require(prop("local","z_mm")["hits"]==prop("standardized","z_mm")["hits"]=="39","Height nesting")
    require(min_scale("z_mm")>5.39 and float(get("local")["factor"])<5,"Height bound")
    # A fallback stayed unresolved. There is one unresolved slot left for two large errors.
    minimum=counts["over_five_mm_nonfallback"]-(counts["corrected_unresolved_height"]-counts["correction_fallbacks"])
    maximum=40-int(prop("local","z_mm")["hits"])
    require(minimum==maximum==counts["coarse_above_five_mm"],"Severe coarse count")
    require(prop("local","rotation_deg")["hits"]==prop("standardized","rotation_deg")["hits"]=="38",
            "Rotation nesting")
    require(min_scale("rotation_deg")*counts["successful_rotation_sd"]>counts["far_rotation_miss_lower"],
            "Rotation bound")
    # Exact ratio envelope for the common widening of the successful rotation widths.
    from fractions import Fraction as F
    s,b=F(".044552"),F(".24967")
    r=(1+s)/(1+10*b-19*s)
    require(max(19+38*r*r,57*r)<25,"Nonpositive rotation margin")
    t=F(".10")
    upper=19*(1+s)/(1+20*t-19*s)+38*(1+s)*(1+t)/((1+10*b-19*s)*(1+10*b-19*t))
    require((34-upper)*(t-s)/((1+t)*(1+s)*5200)>F(".00013424"),"Widening bound")


def audit_auxiliary():
    for z in source("support16.csv"):
        expected=16 if z["stage"]=="natural" else 96
        require(0<=int(z["complete"])<=expected,"Mask count")
    for z in source("rotation_two.csv"):
        require(int(z["wrong"])+int(z["useful"])==int(z["resolved"]), "Two-read decision accounting")
        require(int(z["resolved"])+int(z["withheld"])==int(z["attempts"]),"Two-read total")
    for z in source("rotation_two_budget.csv"):
        close(z["frames"],2*int(z["pairs"]))
        close(z["units"],z["pairs"])
    for z in source("rotation_four.csv"):
        require(int(z["wrong"])+int(z["correct"])==int(z["resolved"]), "Four-read decision accounting")
        require(int(z["resolved"])+int(z["withhold"])==int(z["attempts"]),"Four-read total")
    for z in source("rotation_four_budget.csv"):
        design=z["design"]
        require(set(design)<=set("+-") or design in {"dose","power"},"Unknown read schedule")
        frames=4 if design in {"dose","power"} else len(design)
        close(z["frames"],frames*int(z["parents"]))
        close(z["units"],float(z["frames"])/2)
    for kind,field in (("fixed","arm"),("schedule","label")):
        rows=source(kind+"_development.csv")
        for z in rows:
            close(float(z["images"])/2,z["units"])
            close(z["total"],.6*float(z["accuracy"])+.4*float(z["interval"]))
        full=select(rows,**{field:"full"})
        close(full["images"],102)
        close(full["units"],51)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-derived",type=Path,metavar="NEW_DIR",
                      help="Create a new directory with comparisons.csv and contrasts.csv. Existing paths are refused.")
    args=parser.parse_args()
    if args.write_derived is not None:
        try:
            args.write_derived.mkdir(exist_ok=False)
        except OSError:
            parser.error("Choose a new output directory under an existing writable parent.")
    count=check_inputs()
    c,k=combine()
    audit_comparisons(c,k)
    audit_precision()
    audit_auxiliary()
    for name, rows in [("comparisons.csv",c),("contrasts.csv",k)]:
        target=DATA / name
        canonical=table_bytes(rows)
        require(target.read_bytes()==canonical, f"Changed derived table {name}")
        if args.write_derived is not None:
            with (args.write_derived/name).open("xb") as output:
                output.write(canonical)
    print(f"PASS | {count} source tables, {len(c)} summaries, {len(k)} paired comparisons")
    print("PASS | 72 precision rules, exact binomial endpoints, historical tail and auxiliary arithmetic")
    print("Checks are aggregate-only. No instrument, fitting, or secret evaluation.")


if __name__=="__main__":
    main()
