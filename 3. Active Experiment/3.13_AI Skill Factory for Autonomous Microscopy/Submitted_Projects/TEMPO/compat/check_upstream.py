#!/usr/bin/env python3
"""Benchmark-compatibility check (stdlib + git). Compares the CURRENT public MLM3_Challenges / EDMORE with the two
recorded profiles and flags every change that can affect the five skills. Writes results/compat_report.json.

    python3 compat/check_upstream.py              # fetch/clone into upstream/check/ (needs network)
    python3 compat/check_upstream.py --offline    # inspect existing checkouts only

It never runs a skill and never touches final seeds. For behaviour, run:  ./FINAL_VERIFY.sh --compat
"""
import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILES = json.loads((ROOT / "compat" / "profiles.json").read_text())["profiles"]
REPOS = {"MLM3_Challenges": "https://github.com/christophys/MLM3_Challenges.git", "EDMORE": "https://github.com/ben-mengz/EDMORE.git"}
WATCH = {"MLM3_Challenges": ["mlm3/skills.py", "skill_factory/README.md", "requirements.txt"],
         "EDMORE": ["vendor/talos-twin/tem_twin3/engine/core.py", "vendor/talos-twin/tem_twin3/handlers.py", "vendor/talos-twin/tem_twin3/engine/auto.py",
                    "vendor/talos-twin/twin_settings.yaml", "vendor/talos-twin/tem_twin3/engine/imaging.py"]}
# (repo, file, regex, meaning) - markers whose presence/absence changes what a skill must do
MARKERS = [
    ("MLM3_Challenges", "mlm3/skills.py", r'"center_c2_aperture":\s*\{[^}]*"cax":\s*0', "C2 task starts with the beam on the C2 lens axis (centred aperture = null walk)"),
    ("MLM3_Challenges", "mlm3/skills.py", r"reset_defocus\(\)", "defocus readback reset to 0 at task start (relative focus only)"),
    ("MLM3_Challenges", "mlm3/skills.py", r'"calStage"', "stage-calibration reset before each task"),
    ("MLM3_Challenges", "mlm3/skills.py", r'"level":\s*"slight"', "column misalignment level 'slight' at every task start"),
    ("MLM3_Challenges", "mlm3/skills.py", r"rate / \(1 \+ mean_t / 300\.0\)", "score formula success/(1+mean_s/300)"),
    ("MLM3_Challenges", "mlm3/skills.py", r"abs\(d\) < 50", "autofocus threshold 50 nm"),
    ("MLM3_Challenges", "mlm3/skills.py", r"abs\(e\) < 0\.5", "height threshold 0.5 um"),
    ("MLM3_Challenges", "mlm3/skills.py", r"e < 0\.01", "C2 threshold 0.01"),
    ("MLM3_Challenges", "mlm3/skills.py", r"f1 >= 0\.6", "particle F1 threshold 0.6"),
    ("MLM3_Challenges", "mlm3/skills.py", r"err <= 0\.15", "raster threshold 15 %"),
    ("EDMORE", "vendor/talos-twin/tem_twin3/handlers.py", r'"calign", "calStage"', "twin accepts the calStage reset via twin.state (EDMORE PR #12)"),
    ("EDMORE", "vendor/talos-twin/twin_settings.yaml", r"intensity_beam_shift_nm:\s*2000", "twin start-up fixed intensity shift 2000 nm/unit"),
    ("EDMORE", "vendor/talos-twin/tem_twin3/engine/core.py", r"S\.ishift = None", "a misalignment level switches the beam walk to the misalignment model"),
]


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True).stdout.strip()


def ensure(name, base, offline):
    d = base / name
    if not d.exists():
        if offline:
            return None
        subprocess.run(["git", "clone", "-q", REPOS[name], str(d)], check=True)
    elif not offline:
        subprocess.run(["git", "-C", str(d), "fetch", "-q", "origin"], check=False)
        subprocess.run(["git", "-C", str(d), "checkout", "-q", "--detach", "origin/HEAD"], check=False)
    return d


def show(d, commit, path):
    return subprocess.run(["git", "-C", str(d), "show", f"{commit}:{path}"], capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--dir", type=Path, default=ROOT / "upstream" / "check")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    rep = dict(inspected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), repos={}, markers=[], changed_files={}, verdict=[])
    for name in REPOS:
        d = ensure(name, a.dir, a.offline)
        if d is None:
            rep["repos"][name] = "not available (run without --offline)"
            continue
        head = git(d, "rev-parse", "HEAD")
        rep["repos"][name] = dict(head=head, date=git(d, "log", "-1", "--format=%cI"), subject=git(d, "log", "-1", "--format=%s"))
        for prof, p in PROFILES.items():
            c = p[name]
            known = subprocess.run(["git", "-C", str(d), "cat-file", "-e", c + "^{commit}"]).returncode == 0
            files = git(d, "diff", "--name-only", c, head, "--", *WATCH[name]).splitlines() if known else ["<commit not in clone>"]
            rep["changed_files"][f"{name}:{prof}->HEAD"] = files
            rep["repos"][name][f"commits_since_{prof}"] = git(d, "log", "--oneline", f"{c}..{head}").splitlines() if known else None
        for repo, f, rx, meaning in MARKERS:
            if repo != name:
                continue
            row = dict(marker=meaning, file=f)
            for prof, p in PROFILES.items():
                row[prof] = bool(re.search(rx, show(d, p[name], f)))
            row["HEAD"] = bool(re.search(rx, show(d, head, f)))
            rep["markers"].append(row)
    pub = PROFILES["public-2286959"]
    for name in REPOS:
        r = rep["repos"].get(name)
        if isinstance(r, dict) and r["head"] != pub[name]:
            rep["verdict"].append(f"{name} HEAD {r['head'][:7]} differs from the public profile {pub[name][:7]}: re-run ./FINAL_VERIFY.sh --compat and the C2 calibration")
    for m in rep["markers"]:
        if m.get("HEAD") != m.get("public-2286959"):
            rep["verdict"].append(f"marker changed since 2026-12-17: {m['marker']}")
    if not rep["verdict"]:
        rep["verdict"].append("public main matches the public-2286959 profile on every watched marker")
    out = ROOT / "results" / "compat_report.json"
    out.write_text(json.dumps(rep, indent=1))
    for m in rep["markers"]:
        print(f"  {'Y' if m['pinned-d6834ac'] else '-'} {'Y' if m['public-2286959'] else '-'} {'Y' if m['HEAD'] else '-'}  {m['marker']}")
    print("   (columns: pinned, public-2286959, HEAD now)")
    for v in rep["verdict"]:
        print("VERDICT:", v)
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
