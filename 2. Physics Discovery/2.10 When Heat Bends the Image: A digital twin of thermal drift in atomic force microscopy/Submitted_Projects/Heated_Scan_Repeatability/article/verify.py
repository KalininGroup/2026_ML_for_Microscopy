"""Read-only manuscript checks using the supplied tables and recorded digests."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import math
import re
import subprocess
import unicodedata

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
ACK = "3365370c1d64b43919b14ae29224594e7cd1e2e341487153325ca5287e3ab584"
NOISE = "c1fca621715eaf16a1981bcb01f0f66de287d04300b4775259c3943f1973ceeb"
COOL = "46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"


def rows(name):
    with (FIG / name).open() as f:
        return list(csv.DictReader(f))


def read(name):
    return json.loads((FIG / name).read_text())


def document():
    pdf = ROOT / "Thermal-Drift-paper.pdf"
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    assert re.search(r"^Pages:\s+2$", info, re.M)
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    printed = " ".join(unicodedata.normalize("NFKC", text).replace("-\n", "").split())
    tex = (ROOT / "main.tex").read_text()
    statement = tex.split("\\textbf{Author's acknowledgment.} ")[1].split("\\par}")[0]
    assert sha256(statement.encode()).hexdigest() == ACK
    assert sum(p.read_text().count(statement) for p in ROOT.glob("*.tex")) == 1
    assert printed.count(statement) == 1
    assert "Janik Schaude and Tino Hausotte" in printed
    assert "10.5281/zenodo.7318734" in printed and "CC BY 4.0" in printed
    urls = subprocess.check_output(["pdfinfo", "-url", str(pdf)], text=True)
    for doi in ("10.1088/0957-0233/22/9/094016",
                "10.1007/s41871-022-00143-9", "10.5281/zenodo.7318734"):
        assert "https://doi.org/" + doi in urls
    assert "creativecommons.org/licenses/by/4.0/" in urls and "KalininGroup" in urls
    for row in rows("pixel.csv"):
        for key in ("reference_nm", "distorted_nm", "peak_displacement_nm", "height_rms_nm"):
            assert f"{float(row[key]):.3f}" in printed
    assert len((FIG / "vertical.dat").read_text().splitlines()) == 257
    log = ROOT / "build/pass-2.txt"
    if log.exists():
        assert not re.search("Overfull|undefined references", log.read_text())
    return printed


def check_repeats(text):
    audit = read("wait-audit.json")
    assert audit["seals"] == {
        "heaters15": "b1a933fd42a287fbfa71d1e0ce252a7a41c289e3766b07d98eaf09ab4fa48b35",
        "cycles15": "653f672eb9b182054f791ba4389a2485d051d5d55180c4030f9fd6e2abd1f7a5",
    }
    cooldown = rows("cooldown.csv")
    assert [int(r["wait_s"]) for r in cooldown] == list(range(421))
    decisions = rows("cycle-decisions.csv")
    for tag in ("A", "B"):
        series = [float(r[tag + "_nm"]) for r in cooldown]
        idx = min(k for k, z in enumerate(series) if z <= 1.0)
        record = audit["cycles"][tag]
        assert idx == record["single"]
        assert series[idx - 1] > 1 and max(series[idx:]) <= 1
        assert f"{series[0]:.2f} nm" in text
        choices = {r["method"]:r for r in decisions
                   if r["programme"]==tag and float(r["target_nm"])==1}
        single = choices["cold_start_equivalent"]
        assert int(single["extra_s"]) == idx
        assert math.isclose(float(single["peak_at_wait_nm"]),series[idx],abs_tol=1e-12)
        assert int(single["pair_wall_s"]) == 512 + idx
        assert int(choices["periodic"]["extra_s"]) == record["periodic"]
        assert float(choices["periodic"]["periodic_upper_nm"]) <= 1
        for seconds in (idx,512+idx,record["periodic"]):
            assert f"{seconds} s" in text


def digest(name):
    return sha256((FIG / name).read_bytes()).hexdigest()


def manifest(name):
    return {line.split()[1]: line.split()[0]
            for line in (FIG / name).read_text().splitlines()}


def check_seals():
    # Keep original file names inside the published digests. Only the summaries
    # copied into this package can be checked here.
    assert digest("study16-complete.sha256") == COOL
    hashes = manifest("study16-complete.sha256")
    for name in ("design.sha256", "trial.sha256", "locked.sha256",
                 "test-actions.sha256", "shift-actions.sha256"):
        assert digest("study16-" + name) == hashes[name]
        hashes.update(manifest("study16-" + name))
    for name in ("cool16.json", "summary.json", "comparison.csv", "fit.json",
                 "rules.json", "test-outcomes.csv", "shift-outcomes.csv"):
        assert digest("study16-" + name) == hashes[name], name
    assert digest("study16-audit.json") == "79a2caf8b458114c79d8fd14e29d8cfaa28b3a3d1f305d909f6febcbc726abbe"
    assert digest("study16-support.json") == "2ea153db0caea7729c220d6146674b56f0ff92d44bf34858740039ac8ad37ea3"
    assert digest("response-reviewed.sha256") == "caf556b3429ade06073a4a8c19a2a51bcba10221a93e3a65fd9ecc7b172f5ed5"
    hashes = manifest("response-reviewed.sha256")
    for name, original in (("response.md", "RESULTS.md"), ("response-timing.md", "TIMING.md"),
                           ("response-audit.json", "receipt.json"), ("response-summary.json", "operation.json")):
        assert digest(name) == hashes[original]
    assert digest("wait-audit.json") == "26054bd4b8a4b0e74d22f50c551c23c8f310c1040042734b4952f61ff8362361"
    assert digest("approach-summary.json") == "00637d59fa5f9a8184b77cd259058662e20cd6b3ea769d3d28d2ef5b6ec6934c"


def check_restart(text):
    plan = read("study16-cool16.json")
    fit = read("study16-fit.json")
    rules = read("study16-rules.json")
    review = read("study16-audit.json")
    support = read("study16-support.json")
    results = read("study16-summary.json")
    assert plan["setup"] == fit["fit"]["histories"] == 512
    assert (plan["calibrate"], plan["test"], plan["challenge"]) == (2048, 4096, 512)
    assert (plan["bootstrap"], plan["max_early_probability"]) == (10000, .01)
    assert rules["rank"] == review["calibration_rank"] == 10
    assert len(rules["thresholds"]) == 12 and rules["alpha"] < .05
    assert review["complete_sha256"] == support["seal"] == COOL
    assert review["conditional_pass"] and not review["hybrid_pass"]
    assert results["primary"]["conditional_pass"] and not results["primary"]["hybrid_pass"]
    for a, b, c, n in (("assessment", "test", "primary", 4096), ("stress", "shift", "stress", 512)):
        stats, proof, outcome = review[a], support[b], results[c]
        assert stats["n"] == proof["n"] == n
        assert stats["total_deferrals"] == outcome["failed_conflicts"] == 0
        assert stats["max_release_excess"] < 0
        assert proof["observed_floor_matches"] == proof["preceding_witnesses"] == n
        assert outcome["at_floor"] == n and outcome["below_floor"] == 0
        assert proof["noncertified"] == []
        assert min(proof["smallest_accepted_margin_nm"],
                   proof["smallest_preceding_margin_nm"]) > proof["max_support_perturbation_nm"]
    test = {r["method"]:r for r in rows("study16-test-outcomes.csv")}
    shift = {r["method"]:r for r in rows("study16-shift-outcomes.csv")}
    assert len(test) == 35 and len(shift) == 38
    for key in ("HF", "fixed_rate", "observer", "cap_decay_history", "cap_hybrid"):
        r, s = test[key], shift[key]
        assert r["n"] == "4096" and s["n"] == "512"
        assert r["deferred"] == s["deferred"] == "0"
    for panel in (test,shift):
        assert all(panel["four"][k] == panel["HF"][k] for k in panel["four"] if k!="method")
    assert test["observer"]["mean_wait_s"] == test["mechanics_floor"]["mean_wait_s"]
    assert f'{results["primary"]["oracle_gap"]:.2f} s' in text
    pairs = {(r["candidate"],r["fastest"]):r for r in rows("study16-comparison.csv")}
    for note in review["contrasts"]:
        item = pairs[note["candidate"], note["fastest"]]
        assert all(float(item[key]) == note[key] for key in ("seconds","lo95","hi95","ties"))
    main = pairs["observer","four"]
    assert main["refs"].split() == ["command", "NE_box", "four", "HF"]
    assert int(main["faster"]) == int(pairs["observer","mechanics_floor"]["ties"]) == 4096
    assert float(main["lo95"]) > plan["actionable_s"]
    for key in ("four","fixed_rate"):
        c = pairs["observer", key]
        a, b = test[key], test["observer"]
        assert all(r["fail"] == r["deferred"] == "0" for r in (a,b))
        if key == "four":
            check_line(text, a["mean_wait_s"], b["mean_wait_s"], c["seconds"], c, c["faster"])
        else:
            assert f'{float(c["seconds"]):.3f} s' in (ROOT/"README.md").read_text()
    hybrid = pairs["cap_hybrid","cap_decay_history"]
    assert float(hybrid["gain_hi"]) < 0
    assert int(test["cap_hybrid"]["fail"])-int(test["cap_decay_history"]["fail"]) == 7
    diff = float(test["observer"]["mean_wait_s"]) - float(test["cap_decay_history"]["mean_wait_s"])
    assert round(diff,3) == 2.815 and test["cap_decay_history"]["fail"] == "17"
    for k in ("mean_wait_s", "fail"):
        assert test["raw_decay_history"][k] == test["cap_decay_history"][k]
    assert shift["cap_decay_history"]["overrun_s"] == "1"
    noisy = [shift[k] for k in ("noise_observer", "noise_fixed_rate", "noise_HF")]
    assert all(r["mean_wait_s"] == noisy[0]["mean_wait_s"] and r["fail"]=="0" for r in noisy)
    assert all(v in text for v in ("4,096 of 4,096", "512", "1 mK", "1 Hz", "1.2–3.3", "5%"))


def check_line(text, control, candidate, gain, contrast, n):
    expected = (f'{float(control):.3f} {float(candidate):.3f} {float(gain):.2f} '
                f'[{float(contrast["lo95"]):.2f}, {float(contrast["hi95"]):.2f}] {int(n):,}')
    assert expected in text, expected


def check_noise(text):
    assert digest("study18-complete.sha256") == NOISE
    hashes = manifest("study18-complete.sha256")
    for name in ("trial.sha256","design.sha256"):
        assert digest("study18-"+name) == hashes[name]
        hashes.update(manifest("study18-"+name))
    assert digest("study18-plan.json") == hashes["noise18.json"]
    assert digest("study18-summary.json") == hashes["summary.json"]
    assert digest("study18-audit.json") == "14a755420f038b95368f6856feb966ee813a5ec501eefc7d7f9e02632318c264"
    plan = read("study18-plan.json")
    audit = read("study18-audit.json")
    summary = read("study18-summary.json")
    assert audit["complete_sha256"] == NOISE and audit["design_sha256"] == hashes["design.sha256"]
    for name, seal in audit["file_sha256"].items():
        assert digest("study18-audit-"+name) == seal
    assert (plan["regular"],plan["shifted"],plan["draws"]) == (1024,512,10000)
    assert plan["prior_decay"] == read("study16-rules.json")["thresholds"]["decay_history"]
    effects = {(r["panel"],r["rival"]):r for r in rows("study18-audit-effects.csv")}
    for p in ("regular1","regular3","novel1","novel_high","novel_low"):
        prefix = "study18-"+p+"-"
        assert digest(prefix+"panel.sha256") == hashes[p+"/panel.sha256"]
        sub = manifest(prefix+"panel.sha256")
        for name in ("contrasts.csv", "summary.csv"):
            assert digest(prefix+name) == sub[name], (p,name)
        data = {r["method"]:r for r in rows(prefix+"summary.csv")}
        paired = {r["control"]:r for r in rows(prefix+"contrasts.csv")}
        review, result = audit["panels"][p], summary[p]
        n = plan["regular"] if p.startswith("regular") else plan["shifted"]
        assert n == review["episodes"] == result["n"]
        assert result["pass_primary"] == review["verdict"] == (p!="regular3")
        assert review["blocked"] == result["conflicts"] == result["failures"] == review["invalid"] == 0
        assert result["worst_realized_excess"] < 0
        assert result["matched_box"] == review["ties_floor"] == 0
        assert review["smallest_prior_witness_margin_nm"] > 0
        assert review["largest_at_floor_prefix_nm"] < 1
        baseline, candidate = data["union_control"], data["combined"]
        for k in ("HF","observer16","screen18","command18","union_control","shared_lag","combined"):
            row = data[k]
            assert int(row["n"]) == n and row["defer"] == row["fail"] == "0"
        c = paired["union_control"]
        assert int(c["faster"]) + int(c["same"]) == n and int(c["slower"]) == 0
        assert int(c["faster"]) == review["strict_combined_improvements"]
        assert float(c["mean_seconds"]) == review["union_saved_s"]
        assert float(c["rate_lo"]) > 0
        assert (float(c["lo95"]) > 2) == review["verdict"]
        for k in ("faster","same","slower","mean_seconds","lo95","hi95","mean_extra_valid_per_h"):
            assert math.isclose(float(c[k]),float(effects[p,"union_control"][k]),abs_tol=1e-10)
        if p == "regular1":
            assert f'{float(c["mean_seconds"]):.2f} s' in text
            assert int(c["faster"]) == 921 and int(c["same"]) == 103
            assert result["mean_extra_over_box"] == -float(paired["box"]["mean_seconds"])
            assert data["decay"]["fail"] == "304" and data["NE15"]["fail"] == "34"
            assert data["decay"]["defer"] == data["NE15"]["defer"] == "0"
    assert all(s in text for s in ("1,024", "1 mK", "3 mK", "2 s"))


def check_full_history(text):
    roots = {
        "c": ("history19", "36ab762afb48f955884c65e25043c1a264d1029c3298507918da84e93a5ec12c",
              "9e23431bccaffb8346d519beb5033d5536e5cf03ebb1e6199324842321953a52"),
        "s": ("channels19", "b1af58f45b69f1344af8f35356b2373f87c2f0c967e970c154059e82b4b8d394",
              "c74095a576f6b2f6873c3dad28f7a363f371a7fd8738fa13ea780357a832a81c")
    }
    guide = (ROOT/"README.md").read_text()
    for code,(src,seal,verification) in roots.items():
        prefix = "study19"+code+"-"
        assert digest(prefix+"complete.sha256") == seal
        assert digest(prefix+"audit.json") == verification
        audit = read(prefix+"audit.json")
        assert audit.get("complete_sha256",audit.get("complete")) == seal
        h = manifest(prefix+"complete.sha256")
        for name in ("trial.sha256","design.sha256"):
            assert digest(prefix+name) == h[name]
            h.update(manifest(prefix+name))
        assert digest(prefix+"plan.json") == h[src+".json"]
        assert digest(prefix+"summary.json") == h["summary.json"]
        panels = ("regular1","regular3","shift1","shift3") if code=="c" else ("regular1","regular3","novel1")
        for panel in panels:
            key = prefix+panel+"-"
            assert digest(key+"panel.sha256") == h[panel+"/panel.sha256"]
            sub = manifest(key+"panel.sha256")
            assert digest(key+"outcomes.csv") == sub["outcomes.csv"]
            if code == "c":
                assert digest(key+"comparisons.csv") == sub["comparisons.csv"]
    conf = read("study19c-plan.json")
    assert (conf["regular"],conf["shifted"],conf["draws"],conf["improvement_s"]) == (512,256,10000,2)
    assert read("study19s-plan.json")["seed"] != conf["seed"]
    audit = read("study19c-audit.json")["panels"]
    summary = read("study19c-summary.json")
    for p in ("regular1","regular3","shift1","shift3"):
        key = "study19c-"+p+"-"
        data = {r["method"]:r for r in rows(key+"outcomes.csv")}
        pairs = {(r["candidate"],r["control"]):r for r in rows(key+"comparisons.csv")}
        n = 512 if p.startswith("regular") else 256
        a, s = audit[p], summary[p]
        assert len(data) == a["methods"] == 14 and len(pairs) == a["comparisons"] == 15
        assert s["n"] == a["profiles"] == n
        assert all(int(r["n"])==n and r["fail"]==r["deferred"]=="0" for r in data.values())
        assert a["failures"] == s["conflicts"] == s["total_failures"] == s["contra"] == 0
        assert s["max_excess"] < 0 and a["stored_minus_support_nm"] > 0
        assert a["bound_vs_floor_passes"] == n*len(data)
        assert not s["pass_gate"] and not a["matched_primary"] and not a["sparse"]["older_east"]
        if not p.startswith("regular"):
            continue
        base, simple, full = data["before"], data["control"], data["complete"]
        benefit = pairs["control","before"]
        extra = pairs["complete","control"]
        assert int(benefit["earlier"]) + int(benefit["ties"]) == n and benefit["later"] == "0"
        assert float(base["mean_wait_s"])-float(simple["mean_wait_s"]) == float(benefit["wait_saved"])
        assert float(simple["mean_wait_s"])-float(full["mean_wait_s"]) == float(extra["wait_saved"])
        assert float(extra["lo"]) == float(extra["rate_lower"]) == 0
        assert float(extra["hi"]) < conf["improvement_s"]
        check_line(text,base["mean_wait_s"],simple["mean_wait_s"],benefit["wait_saved"],
                   {"lo95":benefit["lo"],"hi95":benefit["hi"]},benefit["earlier"])
        assert f'{float(extra["wait_saved"]):.3f} s' in text
        if p == "regular1":
            assert int(extra["earlier"]) == 2
            for item in (base,simple):
                assert f'{float(item["valid_per_h"]):.3f}' in text
            now = pairs["older_east","pooled"]
            old = next(r for r in rows("study19s-regular1-outcomes.csv") if r["name"]=="SE+NE")
            assert old["gate"] == "True" and now["sparse_pass"] == "False"
            assert old["max_values"] == data["older_east"]["reported_max"] == "18"
            assert old["n"] == "512" and int(now["p95_extra"]) == 8
            assert f'{float(old["lost_s"]):.3f} s' in guide
            assert f'{-float(now["wait_saved"]):.3f} s' in guide
        else:
            assert int(extra["earlier"]) == 1


def check_ramp(text):
    start = "study20f-"
    seal = "96b5daf500397acdc2f34e340a662fd5907cbf3982391ce1300ff29e52ecf25f"
    assert digest(start+"complete.sha256") == seal
    assert digest(start+"audit.json") == "d0c69b0f074fc0190a295d0814f05835f13af4a58f7e6b5c01d447356e2cb400"
    h = manifest(start+"complete.sha256")
    for name in ("design.sha256","trial.sha256"):
        assert digest(start+name) == h[name]
        h.update(manifest(start+name))
    for name in ("comparisons.csv","outcomes.csv","summary.json"):
        assert digest(start+name) == h[name]
    assert digest(start+"plan.json") == h["rampcheck20.json"]
    plan, summary, audit = [read(start+k+".json") for k in ("plan","summary","audit")]
    assert plan["n"] == summary["n"] == 256 and plan["resamples"] == 10000
    assert audit["design"] == h["design.sha256"] and audit["closure"] == seal
    assert summary["pass_gate"] and audit["primary_gate"] and audit["alarms_verified"] == 19968
    assert summary["all_healthy_flags"] == 0 and audit["no_fault_flags"] == [[0]*3]*2
    assert audit["checked"]["false_bound"] == summary["upper95_if_zero"]
    results = rows(start+"outcomes.csv")
    pairs = rows(start+"comparisons.csv")
    assert len(results) == audit["checked"]["table"] == 24
    assert len(pairs) == audit["checked"]["paired"] == 12
    for row in results:
        severity = float(row["loss"])
        level = (1,3).index(int(row["error_mK"]))
        method = audit["order"].index(row["method"])
        col = (0.,0.1,0.25,0.5).index(severity)
        idx = [0] if col == 0 else [col+3*corner for corner in range(4)]
        assert int(row["n"]) == 256 and int(row["episodes"]) == 256*len(idx)
        for k in (1,5,20):
            counts = audit["tallies"]["before_or_at_"+str(k)][level]
            assert int(row["by"+str(k)]) == sum(counts[i][method] for i in idx)
    key = summary["primary"]
    assert (key["error_mK"], key["loss"], key["vs"]) == (3,.25,"common")
    pair = next(r for r in pairs if r["error_mK"]=="3" and r["loss"]=="0.25" and r["vs"]=="common")
    assert all(float(pair[s])==key[s] for s in ("gain","lo","hi","better","tied","worse"))
    audit_pair = audit["primary_3mK_25pct"]
    assert key["gain"] == audit_pair["mean"] and [key["lo"],key["hi"]] == audit_pair["interval95"]
    assert key["lo"] > .10 and (key["better"],key["tied"],key["worse"]) == (104,152,0)
    panel = {(r["method"],float(r["loss"])):r for r in results if r["error_mK"]=="3"}
    assert audit_pair["alarm_at_5"] == [int(panel[m,.25]["by5"]) for m in audit["order"]] == [540,690,820]
    assert (int(panel["signed",.25]["by20"]),int(panel["common",.25]["by20"])) == (1015,695)
    assert (int(panel["signed",.10]["by20"]),int(panel["signed",.10]["miss"])) == (367,657)
    assert all(f'{100*key[k]:.2f}' in text for k in ("gain","lo","hi"))
    assert all(x in text for x in ("20F","0.5 K/s","25%","820/1,024","690","1,015","695",
                                 "0/256","10%","367/1,024","20 s"))


def check_schedule(text):
    prefix = "study20s-"
    root = "21116a90873bc91b5e54078c3e4c0211dbe91b03606127711aad8502a4771759"
    assert digest(prefix+"complete.sha256") == root
    assert digest(prefix+"reviewed.sha256") == "4852dc7c05729e5dc417f3369db3aaf00775a8c5abce2bf7b974c0a5a7ceaf2d"
    h = manifest(prefix+"complete.sha256")
    for name in ("trial.sha256","design.sha256"):
        assert digest(prefix+name) == h[name]
        h.update(manifest(prefix+name))
    assert digest(prefix+"plan.json") == h["schedules20.json"]
    assert digest(prefix+"summary.json") == h["summary.json"]
    reviewed = manifest(prefix+"reviewed.sha256")
    for k in ("receipt.json", "statistics.json"):
        assert digest(prefix+k) == reviewed[k]
    settings = read(prefix+"plan.json")
    audit = read(prefix+"receipt.json")
    stats = read(prefix+"statistics.json")
    summary = read(prefix+"summary.json")
    assert audit["release"] == root and audit["study"] == h["design.sha256"]
    assert audit["stats_sha"] == reviewed["statistics.json"]
    assert len(audit["replay"]) == 12 and sum(r["prefixes"] for r in audit["replay"].values()) == 132
    assert all(r["prefix_error"] == 0 for r in audit["replay"].values())
    assert settings["regular"] == 384 and settings["shifted"] == 192 and settings["draws"] == 10000
    assert settings["seed"] not in (read("study19s-plan.json")["seed"],read("study19c-plan.json")["seed"])
    guide = (ROOT/"README.md").read_text()
    for p in ("regular1","regular3","shift1","shift3"):
        name = prefix+p+"-"
        assert digest(name+"panel.sha256") == h[p+"/panel.sha256"]
        sub = manifest(name+"panel.sha256")
        for k in ("outcomes.csv","comparisons.csv"):
            assert digest(name+k) == sub[k]
        table = {r["name"]:r for r in rows(name+"outcomes.csv")}
        pairs = {(r["name"],r["ref"]):r for r in rows(name+"comparisons.csv")}
        report = stats[p]
        primary = {item["name"]:item for item in summary[p]["primary"]}
        n = settings["regular"] if p.startswith("regular") else settings["shifted"]
        assert summary[p]["n"] == report["n"] == n
        assert summary[p]["flags"] == summary[p]["fails"] == report["conflicts"] == report["failures"] == 0
        assert len(report["methods"]) == len(table) == 29 and report["adjudications"] == n*29
        assert len(report["verified_contrasts"]) == len(pairs) == 16 and report["max_issue_excess"] < 0
        for method in ("anchor_SE+NE", "eight_SE+NE"):
            rule, result, independent = table[method], primary[method], report["methods"][method]
            assert int(rule["n"]) == n and rule["failures"] == "0"
            assert independent["over1800"] == independent["fail"] == 0
            for k, other in (("mean_values","charge"),("lost_s","extra"),("hi","upper_mean"),
                             ("p95","p95"),("worst","worst"),("over5","over5"),("same","equal")):
                assert math.isclose(float(rule[k]),float(result[k]),abs_tol=1e-10)
                assert math.isclose(float(rule[k]),float(independent[other]),abs_tol=1e-10)
            passed = (float(rule["hi"]) < 2 and int(rule["p95"]) <= 5)
            assert passed == result["gate"] == independent["passed"] == audit["primary"][p][method]
            assert passed == (method=="anchor_SE+NE") and rule["gate"] == str(passed)
            assert math.isclose(float(pairs[method,"pooled"]["saved"]),-float(rule["lost_s"]))
        current, dense = table["anchor_SE+NE"], table["pooled"]
        assert table["eight_SE+NE"]["mean_values"] == "18.0"
        assert f'{float(current["lost_s"]):.3f} s' in guide
        if p=="regular1":
            assert int(table["control"]["same"]) == n
            assert dense["mean_values"] == table["control"]["mean_values"]
            assert current["same"]=="241" and current["worst"]=="2"
            assert float(current["hi"]) == .5
            for k in (current,dense):
                assert f'{float(k["mean_values"]):,.2f}' in text
            fraction = float(current["mean_values"])/float(dense["mean_values"])
            assert math.isclose(fraction,report["methods"]["anchor_SE+NE"]["input_fraction"])
            assert f"{100*(1-fraction):.2f}%" in text
            assert f'{float(current["lost_s"]):.3f} s' in text
            assert math.isclose(float(pairs["anchor_SE+NE","old_pair"]["saved"]),4.018229166666667)
        if p=="shift3":
            assert current["worst"]=="7" and current["over5"]=="1"
            assert table["anchor_NE"]["gate"] == "False"
    assert all(z in text for z in ("20S","384","1 Hz","2 s","7 s","18-value"))


def check_response(text):
    report = read("response-summary.json")
    receipt = read("response-audit.json")
    assert report["seal"]["closure"] == receipt["integrity"]["closure"]
    assert receipt["operational_sha"] == digest("response-summary.json")
    assert not receipt["gates"]["operational_gate"]
    assert report["screen"]["actions"]["lag_slow"]["n"] == 512
    assert report["screen"]["actions"]["lag_slow"]["hits"] == 344
    review = (FIG/"response.md").read_text().splitlines()
    for row, lag, hits in ((105,5,344), (105,6,140), (104,6,345)):
        values = next(x for x in review if x.startswith(f"| Row {row}, {lag} seconds |"))
        assert int(values.split("|")[-2]) == hits
        assert str(hits) in (ROOT/"README.md").read_text()


def check_approaches(text):
    summary = {r["method"]: r for r in rows("approach-table.csv")}
    audit = read("approach-summary.json")
    assert audit["exploratory"] and audit["independent_sessions"] == 1 and audit["valid_n"] == 40
    assert audit["data"]["doi"] == "10.5281/zenodo.7318734"
    assert audit["data"]["license"] == "cc-by-4.0"
    assert [int(r["approach"]) for r in rows("calibration-errors.csv")] == list(range(11,51))
    for key, n in (("last", 0), ("prefix_setup", 450), ("prefix_running", 450)):
        assert int(summary[key]["current_points"]) == n
        assert f'{float(summary[key]["MAE_nm"]):.3f} nm' in text
    before = next(q for q in audit["comparison"] if q["against"] == "before" and q["method"]=="prefix_setup")
    assert before["wins"] == 39 and before["losses"] == 1 and "39 of 40" in text
    result = next(q for q in audit["comparison"] if q["against"] == "matched_prefix")
    assert not result["passes"] and result["strongest"] == "prefix_running"
    assert result["block_interval_nm"][0] < 0 < result["block_interval_nm"][1]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    printed = document()
    check_seals()
    check_repeats(printed)
    check_restart(printed)
    check_noise(printed)
    check_full_history(printed)
    check_ramp(printed)
    check_schedule(printed)
    check_response(printed)
    check_approaches(printed)
    print("PASS two pages, acknowledgment, references, twin, rescan, 16C, 18N, 19S, 19C, 20F and 20S evidence, supplemental marker timing and metrology")
