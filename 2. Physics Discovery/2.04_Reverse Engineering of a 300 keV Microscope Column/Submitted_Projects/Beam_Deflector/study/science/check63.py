"""Read only the nine released aggregate files. Check identities, accounting and decisions."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
DEFAULT=ROOT.parent/"evidence"/"recovery"/"assessment"
MANIFEST="735ff812b13ea2106fae45283b6f36a3373798a2e877fcfe3eb756c6e54b60cc"
N=63
COLS=52
NAMES=("full","distance","no_current","original","physical_match","static_match","physics","static")
GUN=("gun_deflector.z_mm","gun_deflector.gain_mT_per_unit","gun_deflector.rotation_deg")


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def near(x,y):
    require(math.isclose(float(x),float(y),abs_tol=3e-12,rel_tol=3e-12),f"Aggregate mismatch {x} vs {y}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_exports(directory):
    lock=(DATA/"assessment.sha256").read_bytes()
    require(sha(lock)==MANIFEST, "63-column aggregate manifest changed")
    results={}
    names={"summary","contrasts","adverse","properties","classes","triples","paired_triples","costs","decision"}
    for line in lock.decode().splitlines():
        expected, tag=line.split("  ",1)
        file=Path(tag)
        require(file.parent==Path("assessment") and file.stem in names,"Invalid export path")
        path=directory/file.name
        require(not path.is_symlink(), "Unexpected link in aggregate release")
        z=path.read_bytes()
        require(sha(z)==expected, f"Export changed: {file.name}")
        results[file.stem]=json.loads(z) if file.suffix==".json" else list(csv.DictReader(io.StringIO(z.decode())))
    require(len(results)==9 and set(results)==names,"Incomplete release")
    return results


def unique(rows,key):
    m={r[key]:r for r in rows}
    require(len(rows)==len(m),f"Repeated {key}")
    return m


def reconcile(d):
    summary=unique(d["summary"],"arm")
    cost=d["costs"]
    require(set(summary)==set(NAMES) and cost["columns"]==N==cost["metered_pairs"]==cost["server_exits_verified"],
            "Unexpected roster or receipt count")
    require(cost["verified_unchanged_cli"] and sum(cost["lane_assigned_counts"])==N, "Missing meter checks")
    near(cost["images"],N*102)
    near(cost["units"],N*51)
    near(cost["exposure_s"],N*102*130e-6)
    near(cost["cpu"],cost["lane_sum"]+cost["conservative_extra_seconds"])
    require(cost["cpu"]<15100, "Camera CPU limit exceeded")
    fields={}
    require(len(d["properties"])==len(NAMES)*COLS,"Property table size")
    for name in NAMES:
        s=summary[name]
        require(int(s["columns"])==N and int(s["properties"])==N*COLS and int(s["gun_n"])==3*N,
                "Invalid denominator")
        near(s["images"],cost["images"]);near(s["units"],cost["units"])
        values=unique([z for z in d["properties"] if z["arm"]==name],"parameter")
        fields[name]=values
        require(len(values)==COLS and set(GUN)<=values.keys(),"Missing property")
        require(set(values)==set(fields["full"]), "Property names changed")
        for parameter,row in values.items():
            near(row["component_score"],.6*float(row["accuracy"])+.4*float(row["interval"]))
            require(int(row["columns"])==N and sum(int(row[k]) for k in ("well","coarse","unresolved"))==N,
                    "Class counts do not add up")
            require(0<=int(row["false_tight"])<=int(row["tight"])<=N and 0<=int(row["covered"])<=N,
                    "Property count out of range")
            if parameter not in GUN:
                for key in set(row)-{"arm","parameter"}:
                    near(row[key], fields["full"][parameter][key])
        for key in ("covered","tight","false_tight","well","coarse","unresolved"):
            near(s[key], sum(int(z[key]) for z in values.values()))
        for key,field in [("total","component_score"),("accuracy","accuracy"),("interval","interval"),
                          ("mean_prior_scaled_halfwidth","halfwidth_prior")]:
            near(s[key],math.fsum(float(z[field]) for z in values.values())/COLS)
        near(s["height_mae_mm"],values[GUN[0]]["mae_native"])
        near(s["height_mae_mm"],2*float(values[GUN[0]]["mae_prior"]))
        near(s["gun_covered"],sum(int(values[p]["covered"]) for p in GUN))
    full=summary["full"]
    events=unique(d["adverse"],"comparator")
    require(set(events)==set(NAMES[1:]),"Expected seven paired adverse comparisons")
    for key,counts in events.items():
        for metric,added,removed in (("false_tight","new_false_tight","removed_false_tight"),
                                    ("height_over_5","new_height_over_5","recovered_height_over_5"),
                                    ("policy_failures","new_failures","corrected_failures"),
                                    ("whole_covered","gained_whole","lost_whole")):
            near(int(full[metric])-int(summary[key][metric]),int(counts[added])-int(counts[removed]))
        changes=[r for r in d["classes"] if r["comparator"]==key]
        require(len(changes)==9, "Missing class pair")
        for label,field in [("well","well"),("coarse","coarse"),("not","unresolved")]:
            for target,attr in [(full,"to_full_label"),(summary[key],"from_label")]:
                near(target[field],sum(int(r["properties"]) for r in changes if r[attr]==label))
    pairs={(z["metric"],z["against"]):z for z in d["contrasts"]}
    definitions={"total":("total",1),"accuracy":("accuracy",1),"interval":("interval",1),
                 "height_saved_mm":("height_mae_mm",-1),"coverage":("covered",1/(N*COLS)),
                 "whole_column":("whole_covered",1/N),"narrower_halfwidth":("mean_prior_scaled_halfwidth",-1)}
    require(len(pairs)==len(d["contrasts"])==len(definitions)*len(NAMES),"Contrast count changed")
    for metric,(field,weight) in definitions.items():
        comp={j:weight*float(summary[j][field]) for j in NAMES}
        for other in (*NAMES[1:],"best_7"):
            row=pairs[metric,other]
            baseline=max(comp[j] for j in NAMES[1:]) if other=="best_7" else comp[other]
            near(comp[row["observed"]],baseline)
            near(row["full_advantage"],comp["full"]-baseline)
            require(int(row["columns"])==N and sum(int(row[k]) for k in ("wins","ties","losses"))==N,
                    "Paired count discrepancy")
            require(float(row["lower"])<=float(row["upper"]),"Unordered bootstrap interval")
    combinations=math.comb(N,3)
    require(combinations==39711 and math.comb(N-1,2)==1891,"Triple counts changed")
    for scope,group in (("four",NAMES[:4]),("eight",NAMES)):
        tab=unique([row for row in d["triples"] if row["scope"]==scope],"arm")
        require(set(tab)==set(group), "Triple scope changed")
        for key,row in tab.items():
            near(row["mean"],summary[key]["total"])
            near(row["strict_fraction"],int(row["strict_first"])/combinations)
            near(row["shared_fraction"],int(row["shared_first"])/combinations)
            require(sum(int(row[k]) for k in ("strict_first","shared_first","not_first"))==int(row["triples"])==combinations,
                    "Triple allocation error")
        require(sum(int(row["strict_first"]) for row in tab.values())==combinations and
                sum(int(row["shared_first"]) for row in tab.values())==0, "Expected no shared firsts on this release")
    for other,row in unique(d["paired_triples"],"arm").items():
        require(row["comparison"]=="arm_minus_full" and
                sum(int(row[k]) for k in ("better","tie","worse"))==int(row["triples"])==combinations, "Triple contrast")
        near(row["mean"],float(summary[other]["total"])-float(full["total"]))
    primary=pairs["total","distance"]
    height=pairs["height_saved_mm","distance"]
    decision=d["decision"]
    gain_pass=(float(primary["full_advantage"])>=.0005 and float(primary["lower"])>0
               and float(height["full_advantage"])>0 and float(height["lower"])>0)
    current_pass=all(float(pairs[k,"no_current"]["lower"])>0 for k in ("height_saved_mm","total"))
    harm_pass=not any(int(events["distance"][k]) for k in ("new_height_over_5","new_failures","lost_whole","new_false_tight"))
    preference=gain_pass and harm_pass and float(pairs["total","best_7"]["lower"])>0
    require((gain_pass,current_pass,harm_pass,preference)==tuple(decision[name] for name in
            ("primary_increment","current_increment","no_new_harms_vs_distance","numerical_preference")), "Gate mismatch")
    require(decision["best_alternative"]==pairs["total","best_7"]["observed"],"Comparator mismatch")

    # Linear score decomposition at the level of released component means.
    effects=[]; counts=[]
    for other in NAMES:
        row=summary[other]
        part=[(float(fields["full"][k]["component_score"])-float(fields[other][k]["component_score"]))/COLS for k in GUN]
        near(sum(part),float(full["total"])-float(row["total"]))
        def value(metric,stat):
            return pairs[metric,other][stat] if other!="full" else ""
        adverse=events.get(other,{})
        effects.append(dict(method=other,score=row["total"],height_mae_mm=row["height_mae_mm"],
             score_gain=value("total","full_advantage"),score_low=value("total","lower"),score_high=value("total","upper"),
             score_wins=value("total","wins"),score_ties=value("total","ties"),score_losses=value("total","losses"),
             height_saved_mm=value("height_saved_mm","full_advantage"),height_low_mm=value("height_saved_mm","lower"),
             height_high_mm=value("height_saved_mm","upper"),height_wins=value("height_saved_mm","wins"),
             height_ties=value("height_saved_mm","ties"),height_losses=value("height_saved_mm","losses"),
             score_from_height=part[0],score_from_gain=part[1],score_from_rotation=part[2],
             new_false_tight=adverse.get("new_false_tight",""),removed_false_tight=adverse.get("removed_false_tight",""),
             gained_whole=adverse.get("gained_whole",""),lost_whole=adverse.get("lost_whole","")))
        for label,count,base in (("properties_covered","covered","properties"),("columns_covered","whole_covered","columns"),
                                ("false_tight_per_claim","false_tight","tight"),("false_tight_per_column","false_tight_columns","columns")):
            h,n=int(row[count]),int(row[base])
            require(0<=h<=n and n>0,"Invalid reporting denominator")
            counts.append(dict(method=other,measure=label,count=h,denominator=n,rate=h/n))
    return effects,counts


def serialize(rows):
    f=io.StringIO(newline="")
    writer=csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assessment",type=Path,default=DEFAULT,help="Path to the verified assessment aggregates")
    p.add_argument("--write-derived",type=Path,metavar="NEW_DIR",
                      help="Create a new directory with effects63.csv and reliability63.csv. Existing paths are refused.")
    a=p.parse_args()
    if a.write_derived is not None:
        try:
            a.write_derived.mkdir(exist_ok=False)
        except OSError:
            p.error("Choose a new output directory under an existing writable parent.")
    effects,counts=reconcile(read_exports(a.assessment))
    for stem,rows in (("effects63",effects),("reliability63",counts)):
        dest=DATA/(stem+".csv")
        expected=serialize(rows)
        require(dest.read_bytes()==expected, f"Changed derived table {dest.name}")
        if a.write_derived is not None:
            with (a.write_derived/dest.name).open("xb") as output:
                output.write(expected)
    print("PASS | 9 digest-verified aggregates, 8 methods, 416 property rows, 56 contrasts, 2 triple summaries")
    print("All decision flags and chart inputs agree. No case data or resampling used.")


if __name__=="__main__":
    main()
