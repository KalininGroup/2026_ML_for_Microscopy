#!/usr/bin/env python3
"""Offline replay for task 3.10. Python 3.10+, standard library only, no arguments.

Verifies the SHA-256 of every shipped file, rebuilds the compact evidence tables from the
original sources and recomputes the headline numbers. Checks are plain `if ...: fail` so
they still hold under `python -O`. Writes nothing.
"""
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MANIFEST = {
    "SOLVER_PIN.json": "9bef6ee2e4d8ba7b5e853d0a1f56d0e197b659f8353ec1a9706fea6dc99ab7fd",
    "verify_solver.py": "f11a1fc2adcdf4201b47f4496b825e7afc565a97c9c3c1882b1ccb0414a23a24",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0224.json": "16ca96168f6d7c552526dcd4657ed3a73b34e136573bdf85643e22ff15afaf38",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0235.json": "798f59a9ad27f28c7d7aec165b1d714a9d5ee4c0915307af8ab4ff29a2eac56b",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0304.json": "ec6590f7c4ae6e13ccec730879fa06e471885840e03b10a327468d5eedca0809",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0336.json": "0880a601788e3be50f16326be484f6a56794c1a50d5d0b33297c79955621797f",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0411.json": "5b3c7c5579a6109c7593c4823b0b3986eccfa150a3a32a3b7a821ed3185b6d5a",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0449.json": "e0832336475e816c54e1045d72d08a29570509277bdd5c07b9bed7c70e12eccc",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0539.json": "729e574f49b26dc8cd7bd62763f449c4324f086c45667fa1864e09e3872b3edd",
    "sources/frane-8884e4f/tasks/3.10-frane/research/zou47-audit-0646.json": "9f27ae58ca0f38ce9f534d9da0698a26679e303e965b2db841a35b537c1b8333",
    "sources/frane-8884e4f/tasks/3.10-frane/solutions/frane/results/baseline.json": "b50cb6cbd4f20171e10ee83e1e41e5a4d9a2e988919138a46efc63ef10f4a117",
    "sources/frane-8884e4f/tasks/3.10-frane/solutions/frane/results/final_scores.json": "f586cce2d61a71b13a50571185b401f06657893467275adaa1d824e120f40298",
    "sources/frane-8884e4f/tasks/3.10-frane/solutions/frane/results/freeze.json": "e4c6d2864891e38afd63ae81a3806e6eedc37610941f9f642dde37e4b2de76ca",
    "sources/local-reconstruction/final.json": "005dc7cecb753be4ae5c8216b09b421ffc24efd558419d9b85c64e6304ff2cf3",
    "sources/pin/SOLVER_PIN.json": "9bef6ee2e4d8ba7b5e853d0a1f56d0e197b659f8353ec1a9706fea6dc99ab7fd",
    "evidence/baseline_paired_40.csv": "762ac8e6b452ab8b346968884947105c675b5ff3d3246c8aa99ef2346027acfa",
    "evidence/v2_validation_50_scans.csv": "72d5cad31a44019f869ec051261a525df337426201214dfcf05b125481a0ed65"
}


def fail(reason):
    print("FAIL " + reason, file=sys.stderr)
    raise SystemExit(1)


def require(condition, reason):
    if not condition:
        fail(reason)


def check_files():
    """Every file under sources/ and evidence/ must be listed with its digest, and nothing else."""
    found = {}
    for name in ("SOLVER_PIN.json", "verify_solver.py"):
        if (HERE / name).is_file():
            found[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    for sub in ("sources", "evidence"):
        base = HERE / sub
        require(base.is_dir(), "missing folder " + sub)
        for p in sorted(base.rglob("*")):
            require(not p.is_symlink(), "symbolic link " + p.name)
            if p.is_file():
                found[p.relative_to(HERE).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    allowed = {"README.md", "replay.py", "sources", "evidence", "SOLVER_PIN.json", "verify_solver.py"}
    stray = sorted(p.name for p in HERE.iterdir() if p.name not in allowed)
    require(not stray, "unlisted entry " + ", ".join(stray))
    for name, digest in MANIFEST.items():
        require(name in found, "missing file " + name)
        require(found[name] == digest, "digest mismatch " + name)
    extra = sorted(set(found) - set(MANIFEST))
    require(not extra, "unlisted file " + ", ".join(extra))
    return len(MANIFEST)


def read(name):
    return (HERE / name).read_bytes()


def table(rows, fields):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([r[f] for f in fields])
    return out.getvalue().encode()


import math

F = "sources/frane-8884e4f/tasks/3.10-frane/"
R = F + "solutions/frane/results/"
FINAL, BASE, FREEZE = R + "final_scores.json", R + "baseline.json", R + "freeze.json"
AUDITS = ["0224", "0235", "0304", "0336", "0411", "0449", "0539", "0646"]
LATER = "sources/local-reconstruction/final.json"
PIN = "sources/pin/SOLVER_PIN.json"


def jload(name):
    return json.loads(read(name).decode())


def macro_f1(per_scan):
    f1 = []
    for c in range(5):
        tp = sum(1 for p in per_scan if p["degradation_class"] == c and p["predicted_class"] == c)
        fp = sum(1 for p in per_scan if p["degradation_class"] != c and p["predicted_class"] == c)
        fn = sum(1 for p in per_scan if p["degradation_class"] == c and p["predicted_class"] != c)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(f1) / 5


def derive():
    d = jload(FINAL)
    rows = []
    for name in ("val_official", "val_strict"):
        for p in d[name]["per_scan"]:
            rows.append(dict(threshold=name, scan=p["scan_id"], true_class=p["degradation_class"],
                             predicted_class=p["predicted_class"], alarm=int(p["predicted_onset"] >= 0),
                             outcome=p.get("outcome", ""), latency_lines=p.get("latency_lines", ""),
                             source=p["source"]))
    base = jload(BASE)["paired_delays"]
    brow = [dict(scan=k, ours_lines=base["ours"][k], baseline_lines=base["baseline"][k]) for k in sorted(base["ours"])]
    return {"evidence/v2_validation_50_scans.csv": table(rows, ["threshold", "scan", "true_class", "predicted_class", "alarm",
                                                                 "outcome", "latency_lines", "source"]),
            "evidence/baseline_paired_40.csv": table(brow, ["scan", "ours_lines", "baseline_lines"])}


def load(name):
    return list(csv.DictReader(io.StringIO(read(name).decode())))


def block(rows, thr):
    r = [x for x in rows if x["threshold"] == thr]
    require(len(r) == 50, "50 scans")
    clean = [x for x in r if x["true_class"] == "0"]
    dam = [x for x in r if x["true_class"] != "0"]
    require(len(clean) == 10 and len(dam) == 40, "10 clean + 40 damaged")
    out = {k: sum(x["outcome"] == k for x in dam) for k in ("valid", "premature", "missed")}
    lat = [float(x["latency_lines"]) for x in dam]
    valid = [float(x["latency_lines"]) for x in dam if x["outcome"] == "valid"]
    ps = [dict(degradation_class=int(x["true_class"]), predicted_class=int(x["predicted_class"])) for x in r]
    return dict(damaged_valid_premature_missed=[out["valid"], out["premature"], out["missed"]],
                clean_alarms="%d/10" % sum(int(x["alarm"]) for x in clean),
                mean_delay_lines_all_40=round(mean(lat), 3), median_delay_lines_all_40=(sorted(lat)[19] + sorted(lat)[20]) / 2,
                mean_delay_valid_only=round(mean(valid), 1), macro_f1=round(macro_f1(ps), 4))


def main():
    nfiles = check_files()
    for name, data in derive().items():
        require(read(name) == data, "evidence does not match sources: " + name)
    out = {}
    ev = load("evidence/v2_validation_50_scans.csv")

    # Block 1: the frozen v2 detector on the 50 public validation scans (simulated damage), the original result
    off = block(ev, "val_official")
    strict = block(ev, "val_strict")
    require(off == dict(damaged_valid_premature_missed=[35, 2, 3], clean_alarms="1/10", mean_delay_lines_all_40=74.45,
                        median_delay_lines_all_40=3.0, mean_delay_valid_only=28.6, macro_f1=0.8198), "v2 official %r" % off)
    require(strict["clean_alarms"] == "1/10" and strict["mean_delay_lines_all_40"] == 72.925, "v2 strict %r" % strict)
    summ = jload(FINAL)["val_official"]["summary"]
    require(abs(summ["macro_f1"] - 0.819770817417876) < 1e-12 and summ["tau"] == 0.5036087936832458, "recorded summary")
    out["1_frozen_v2_public_validation_50_simulated_scans"] = dict(official_threshold=off, strict_threshold=strict,
        note="threshold 0.5036087936832458 chosen on public training scans; both clean-alarm rates 10% exceed the 5% target")

    # baseline: organisers' detector on the same 40 damaged scans
    pairs = load("evidence/baseline_paired_40.csv")
    ours, theirs = [float(x["ours_lines"]) for x in pairs], [float(x["baseline_lines"]) for x in pairs]
    require(len(pairs) == 40 and round(mean(ours), 3) == 74.45 and round(mean(theirs), 3) == 283.175, "paired delays")
    bsum = jload(BASE)["summary"]
    cm = bsum["confusion_true_by_predicted"]
    f1 = []
    for c in range(5):
        tp, fp = cm[c][c], sum(cm[r][c] for r in range(5)) - cm[c][c]
        fn = sum(cm[c]) - cm[c][c]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    require(round(mean(f1), 4) == 0.2514 and bsum["trigger_outcomes_degraded"] == dict(valid=16, premature=1, missed=23)
            and bsum["false_alarm_rate_clean"] == 0.1, "baseline")
    out["1_baseline_organisers_detector_same_scans"] = dict(damaged_valid_premature_missed=[16, 1, 23], clean_alarms="1/10",
        mean_delay_lines_all_40=round(mean(theirs), 3), macro_f1=round(mean(f1), 4),
        paired_mean_difference_lines=round(mean(ours) - mean(theirs), 3), recorded_counts_note="baseline counts read from baseline.json summary")

    # frozen files = pinned public solver files
    pin = jload(PIN)["files"]
    frozen = jload(FREEZE)["sha256"]
    path_ok = {k: pin.get(k) == v for k, v in frozen.items()}
    require(all(path_ok.values()), "frozen file differs from pinned solver: %r" % [k for k, v in path_ok.items() if not v])
    out["1_frozen_files_match_pinned_public_solver"] = sorted(frozen)

    # Block 2: retrospective research checks that are NOT the frozen v2 adapter. Never pooled.
    notes = {}
    for a in AUDITS:
        notes[a] = jload(F + "research/zou47-audit-%s.json" % a)["finding"]
    bound = round(100 * (1 - 0.05 ** (1 / 60)), 4)
    require(bound == 4.8703, "zero of 60 upper bound %r" % bound)
    text = json.dumps(jload(F + "research/zou47-audit-0646.json"))
    for needle in ("zero clean alarms in 60 independent test scans", "4.8703%", "46 and 5 to 47.0625 and 9", "seven of eight doubles"):
        require(needle in text, "audit 0646 text " + needle)
    out["2_retrospective_matched_synthetic_review_119"] = dict(
        scope="two research methods (causal, persistent) compared with each other; not the frozen adapter; replay of synthetic force data",
        clean_alarms="0/60", one_sided_95pct_upper_bound_percent=bound, doubles_caught_each="7/8",
        mean_penalty_lines="46 -> 47.0625", median_penalty_lines="5 -> 9", strict_double_conditions="both failed",
        verdict="no improvement over v2 is established; hold all proposed detector changes, keep frozen v2")
    out["2_retrospective_other_audit_findings_not_pooled"] = notes

    # Block 3: later reconstruction package (local, unreleased); separate from v2 outputs
    later = jload(LATER)
    require(round(later["radius"]["v2"] - later["radius"]["new"], 3) == round(later["radius"]["gain"], 3) == 1.51
            and round(later["surface"]["gain"], 3) == 0.996 and later["type"]["v2"] == later["type"]["new"]
            and later["alarm_identical_scans"] == later["n"] == 600, "later block")
    out["3_later_reconstruction_600_separate_simulations"] = dict(
        radius_gain_nm=round(later["radius"]["gain"], 3), radius_gain_CI95_recorded=[round(x, 3) for x in later["radius"]["gain_ci"]],
        surface_gain_nm=round(later["surface"]["gain"], 3), surface_gain_CI95_recorded=[round(x, 3) for x in later["surface"]["gain_ci"]],
        type_macro_f1_v2_equals_new=round(later["type"]["v2"], 4), alarms_identical_on="600/600 scans",
        status="local, unreleased package; confidence intervals recorded not recomputed; no claim for the original v2 output")

    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("PASS task 3.10: %d shipped files verified." % nfiles)
    print("  [1] Frozen v2, 50 public validation scans, simulated damage: 35/40 valid (2 early, 3 missed), clean alarms 1/10, mean delay 74.45 lines, median 3")
    print("      organisers' baseline on the same scans: 16/40 valid, clean alarms 1/10, mean delay 283.175 lines (macro-F1 0.2514 vs 0.8198)")
    print("      LIMITS: clean alarm rate 10% misses the 5% target; 20 of the 50 scans were used before; damage is simulated; blind score unknown")
    print("  [2] RETROSPECTIVE, separate: matched synthetic check 0/60 clean alarms (upper bound 4.8703%), 7/8 doubles; compares research methods, not v2. HOLD, keep v2")
    print("  [3] LATER reconstruction, separate: radius gain 1.510 nm, surface gain 0.996 nm on 600 other simulations; alarms and type unchanged")
    print("  SCOPE: saved results only; no blind files, no organiser code or inputs, no new runs. Blocks 1, 2 and 3 are never pooled.")


if __name__ == "__main__":
    main()
