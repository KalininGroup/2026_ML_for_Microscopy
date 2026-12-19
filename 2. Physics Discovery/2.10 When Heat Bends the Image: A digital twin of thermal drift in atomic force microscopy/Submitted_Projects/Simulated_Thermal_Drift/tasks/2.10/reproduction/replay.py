#!/usr/bin/env python3
"""Replay of MIC3 task 2.10 (AFM thermal drift twin) from saved rows. Python 3.10+, standard library only, no arguments, any working directory."""
import csv, hashlib, io, json, math, os, random, statistics, sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("FAIL needs Python 3.10 or newer")

ROOT = Path(__file__).resolve().parent
TASK = "2.10"
# Every file of this package except replay.py itself: relative path -> [sha256, size]. replay.py is the trust root;
# its own digest is printed on success and is quoted in README.md and in the hand-off message.
MANIFEST = {
 "README.md": [
  "390e3292abaa58db8763ec088df3f63f8e045e9584f182c4dfdc7ef614f08de3",
  5820
 ],
 "SHA256SUMS": [
  "431c106baba65d30271af30796f53b10594ad43ffd78315d7d0395fccf00786f",
  4897
 ],
 "evidence/final_summary.json": [
  "2c72fed8572beabdff3426783f7f360985d2fe3f0c7f3071c3a35f861c1016a2",
  13294
 ],
 "evidence/final_verdicts.json": [
  "079ea18c1154d99787fd6429d0d90c4b2dbb7c7da921bb6e8c37c720c41696f7",
  2296
 ],
 "evidence/repro.json": [
  "8cb3205c593a30a772e4d5c23ce9e825c692839cb491611e4baa10c013d2069c",
  354
 ],
 "evidence/repro_cases.csv": [
  "e2de73b344c96d9fb95a6c275bc6aae5c92d969f9e3981a32e97bf53a24b7bcb",
  31176
 ],
 "evidence/stress_final_summary.json": [
  "ad4c353ca545ff1a4a9097394b6a61ddf6f96ebee5b01a92d8056281ce7ebeb9",
  91650
 ],
 "solver/FREEZE.txt": [
  "ca4bf0dac0ae89d43977ddf288c9514765b49bf76fbe308f028581e419cf82f9",
  94
 ],
 "solver/PLAN.md": [
  "be8695e15d84453b245279b67acfd9f6c6211e1fe0df5e830c1fe06a4a464586",
  5018
 ],
 "solver/README.md": [
  "24e68e9dda1bf3584bf275a46a7e84157dfc3e5c0efb7e99fd7ed3cb8dd0d9df",
  8202
 ],
 "solver/diagnose.py": [
  "7572bea017d458fbf43a5c3ebebfd993ff21fc01f17015efd035a31347810868",
  3449
 ],
 "solver/estimators.py": [
  "74d0b77d5537eca67661e1d38fad615ec0e3f0e10a46c2ee785a2e30e8711b23",
  6499
 ],
 "solver/evaluate.py": [
  "116cf53eb9a9ca4bf6a652349fd823c06dc78fbae8d83e2e1802abaf98e9af6e",
  2867
 ],
 "solver/explore.py": [
  "75bc68058aeb4d20adab130c1b8c2999067620f19db24f569942d68207cc5e1b",
  3000
 ],
 "solver/final.py": [
  "a48799e563b6a78c3caa2f553cba3fb659febf566b47d6de6912d75f0373709b",
  4199
 ],
 "solver/notebooks/01_thermal_drift_twin.ipynb": [
  "4cc6b84f624f0b5d6be00ff198506fc4b102406f725238cc2a2e44a03962aaa3",
  649739
 ],
 "solver/old_baseline/t210_thermal_drift.py": [
  "d3299c06259e790e29bf8f78d03f28ba6f75e7be181d6ca41511cd03b5240906",
  6256
 ],
 "solver/programmes.json": [
  "df1ffb65630ebb17697e4887b0daba26653436eef446a588710a548c14d164f3",
  641
 ],
 "solver/reproduce.py": [
  "5090658eb499521b9aeef7d11ac34e39b3113e8dc6efea7f945e3f33ae429c50",
  4119
 ],
 "solver/requirements.txt": [
  "48861b240f9811b255085845783a0c70fe99146a3269f6290ed063c1c55cca1e",
  112
 ],
 "solver/results/FREEZE.txt": [
  "ca4bf0dac0ae89d43977ddf288c9514765b49bf76fbe308f028581e419cf82f9",
  94
 ],
 "solver/results/checks.txt": [
  "eab3928cd397693c8af8315902fa35ad3655fc94aee9653b97b9b9c15a44fee9",
  637
 ],
 "solver/results/diagnose.json": [
  "a01bfb9c5a36a93cbbadd328cb4dc1c536b9b738a44923418c4a3e199b931f16",
  2126
 ],
 "solver/results/explore.json": [
  "207cdf155e77d3f4ebca8c618523ebf771e8a706a58dd4b584ef6170bca82968",
  2924
 ],
 "solver/results/final_summary.json": [
  "2c72fed8572beabdff3426783f7f360985d2fe3f0c7f3071c3a35f861c1016a2",
  13294
 ],
 "solver/results/final_verdicts.json": [
  "079ea18c1154d99787fd6429d0d90c4b2dbb7c7da921bb6e8c37c720c41696f7",
  2296
 ],
 "solver/results/pillars_run1.json": [
  "65cde2f7eed7c4963a10b49b71d8f5f77feeb92261da215cce47ffb4fb814875",
  404
 ],
 "solver/results/programme_effect.json": [
  "3d146719e87e893fefa3724a1bf5f12b5de3fc784c806a16859034b8479a1ac8",
  2500
 ],
 "solver/run_all.py": [
  "41b937e6b4ac0dde7b556a7f102f8f0df79a6d92e9fab9f268ac2ff14bf9ae15",
  14035
 ],
 "solver/stress/FACTS_FOR_PAPER.md": [
  "63e1d82c78b123295e6f73b6f76ed172029d77daa4df4673759fe17f1a0cce52",
  2669
 ],
 "solver/stress/FREEZE.txt": [
  "6cf5513cddaef2ad2766bdfbd91f9b8a91a04ab921cb101d1b8637388869f77e",
  65
 ],
 "solver/stress/PLAN.md": [
  "97d1fd6d3aa9ac6f0fa9c7ef7444f4070873dc143f4cb8ac3d779e9cdd01873e",
  10204
 ],
 "solver/stress/README.md": [
  "eb4b10390bebd8ecf5853f68f9384d360a5c57a8c06246adf6d425bc19219ba4",
  5113
 ],
 "solver/stress/REPORT.md": [
  "9d89dd50ddef75f2c51ff60101fb4c9c533ef378fe2b4566a5876bb964100590",
  10713
 ],
 "solver/stress/analyze.py": [
  "3aaf386ba7aa7a43810cd084f843f11debd81a8beb20782d25532b084388f4b2",
  4238
 ],
 "solver/stress/core.py": [
  "419073bcc7f04d7282455a76102aece9888cf7bfa2c18ce413028179c94c8c24",
  4531
 ],
 "solver/stress/estimators.py": [
  "74d0b77d5537eca67661e1d38fad615ec0e3f0e10a46c2ee785a2e30e8711b23",
  6499
 ],
 "solver/stress/fig.py": [
  "f5a527e8d0ab34bc24ac2e639dfe9ce801223f1cbef26fabe6a68e8dd0c2f266",
  2807
 ],
 "solver/stress/fig_stress.png": [
  "0d8abf91c79217ff9035b82d9cf16a93115efa9806dcac46d97b2412d592a44c",
  298135
 ],
 "solver/stress/rebuild.py": [
  "5c55381ede0bc28b34a85dacf1cac95f973975bfd3eca16dff130a9c651d6b6c",
  4803
 ],
 "solver/stress/repro.py": [
  "db329e8a5d6f606ed944fd15775f8413f6ac051d8ae1b82c5f8a0a0e3ec82370",
  2779
 ],
 "solver/stress/results/final_cases_NOT_INCLUDED.txt": [
  "27c3a438c12e22af2b82c62e1b6ae481b752044c6a64d1081541501022ec3c19",
  107
 ],
 "solver/stress/results/final_summary.json": [
  "ad4c353ca545ff1a4a9097394b6a61ddf6f96ebee5b01a92d8056281ce7ebeb9",
  91650
 ],
 "solver/stress/results/repro.json": [
  "8cb3205c593a30a772e4d5c23ce9e825c692839cb491611e4baa10c013d2069c",
  354
 ],
 "solver/stress/results/repro_cases.csv": [
  "e2de73b344c96d9fb95a6c275bc6aae5c92d969f9e3981a32e97bf53a24b7bcb",
  31176
 ],
 "solver/stress/results/tables.md": [
  "4940a0335ee5cb10703053b99e34226652136e10446a6f6874735d06fdec5daf",
  5377
 ],
 "solver/stress/results/verify.txt": [
  "dbf72624e5070f0aa10989af5cdc5e054686c6fcb38a64ab58b4845cfd2c5113",
  1177
 ],
 "solver/stress/sim.py": [
  "40d44b6eabdf0d92f2f1bfefa7d26b39139d4cfd87391ed903bff977f8afa465",
  9813
 ],
 "solver/stress/stress.py": [
  "d2f65dc3d6d13ab040838811090d0b30f30e3469ee7775b1052f8c76e8d803ce",
  5564
 ],
 "solver/stress/twin.py": [
  "9c272d98a18e3246fbd9ca5fb237c59c1f50573bf5e18cf1a3e103a45bd9aedd",
  11642
 ],
 "solver/stress/verify.py": [
  "84233d0f0404806ef188d534c56af4cdde66f0e2ec608edcc53f3c6261e4f81b",
  5452
 ],
 "solver/stress/worlds.py": [
  "290cfae00835dffd18ee3f74c5f24cdd971ce011b4c5be3edb1077cbf15b5359",
  4463
 ],
 "solver/test_package.py": [
  "530cf34b072c872497a8d3b47f8b5808cdc598a19093c713dc5b1d14cb5d250d",
  6254
 ],
 "solver/twin.py": [
  "9c272d98a18e3246fbd9ca5fb237c59c1f50573bf5e18cf1a3e103a45bd9aedd",
  11642
 ],
 "solver/worlds.py": [
  "290cfae00835dffd18ee3f74c5f24cdd971ce011b4c5be3edb1077cbf15b5359",
  4463
 ]
}
# Directories that must reproduce a pinned git tree id from their bytes (git object format, SHA-1).
TREES = {"solver": "a43547a05f7b3a111223370f50379d4fa8bc600d"}


class Fail(Exception):
    pass


def need(condition, message):
    """Explicit check. Never an assert statement, so python -O cannot remove it."""
    if not condition:
        raise Fail(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_verified():
    """Read every file once, check the exact set, sizes and SHA-256 digests, and return the verified bytes."""
    found = {}
    for here, dirs, files in os.walk(ROOT, followlinks=False):
        for name in list(dirs):
            need(not os.path.islink(os.path.join(here, name)), "symbolic link directory: " + name)
        for name in files:
            path = Path(here) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel == "replay.py":
                continue
            need(not path.is_symlink() and path.is_file(), "not a regular file: " + rel)
            found[rel] = path
    need(set(found) == set(MANIFEST), "file set differs from the manifest: missing %s, unexpected %s" % (
        sorted(set(MANIFEST) - set(found)), sorted(set(found) - set(MANIFEST))))
    data = {}
    for rel, (digest, size) in sorted(MANIFEST.items()):
        blob = found[rel].read_bytes()
        need(len(blob) == size, "size changed: " + rel)
        need(sha256(blob) == digest, "SHA-256 mismatch: " + rel)
        data[rel] = blob
    return data


def git_tree(data, prefix):
    """Git tree id of the files under prefix/ (all regular, mode 100644)."""
    def build(base):
        children = {}
        for rel in data:
            if rel.startswith(base):
                head, _, rest = rel[len(base):].partition("/")
                children.setdefault(head, bool(rest))
        entries = []
        for name, is_dir in children.items():
            if is_dir:
                entries.append((name + "/", b"40000 " + name.encode() + b"\0" + bytes.fromhex(build(base + name + "/"))))
            else:
                blob = data[base + name]
                oid = hashlib.sha1(b"blob %d\0" % len(blob) + blob).digest()
                entries.append((name, b"100644 " + name.encode() + b"\0" + oid))
        body = b"".join(e for _, e in sorted(entries, key=lambda t: t[0].encode()))
        return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()
    return build(prefix.rstrip("/") + "/")


def rows_of(data, rel):
    return list(csv.DictReader(io.StringIO(data[rel].decode("utf-8"))))


def jload(data, rel):
    return json.loads(data[rel].decode("utf-8"))


def close(a, b, tol, label):
    need(abs(a - b) <= tol, "%s: recomputed %r, recorded %r (tolerance %g)" % (label, a, b, tol))


def quantile(sorted_values, q):
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(values, reps=20000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return quantile(means, 0.025), quantile(means, 0.975)

FINAL_FILES = ["PLAN.md", "twin.py", "worlds.py", "estimators.py", "evaluate.py", "final.py"]
STRESS_FILES = ["PLAN.md", "sim.py", "core.py", "stress.py", "analyze.py", "twin.py", "worlds.py", "estimators.py"]
S = "solver/"
EVIDENCE = {  # compact evidence copy -> identical file in the pinned solver tree
    "evidence/repro_cases.csv": S + "stress/results/repro_cases.csv",
    "evidence/repro.json": S + "stress/results/repro.json",
    "evidence/final_summary.json": S + "results/final_summary.json",
    "evidence/final_verdicts.json": S + "results/final_verdicts.json",
    "evidence/stress_final_summary.json": S + "stress/results/final_summary.json",
}


def per_world(rows, arm, key):
    out = {}
    for r in rows:
        if r["arm"] == arm and r["phase"] == "hold early":
            out.setdefault(r["world"], []).append(float(r[key]))
    return {w: sum(v) / len(v) for w, v in out.items()}


def run(data):
    for ev, src in EVIDENCE.items():
        need(data[ev] == data[src], ev + " differs from the pinned solver file")
    # 1. frozen-code digests recomputed from the solver bytes
    final_digest = hashlib.sha256(b"".join(data[S + f] for f in FINAL_FILES)).hexdigest()
    need(final_digest == data[S + "FREEZE.txt"].split()[0].decode(), "final FREEZE digest")
    need(final_digest == jload(data, S + "results/final_summary.json")["freeze_sha256"], "summary freeze digest")
    stress_digest = hashlib.sha256(b"".join(data[S + "stress/" + f] for f in STRESS_FILES)).hexdigest()
    need(stress_digest == data[S + "stress/FREEZE.txt"].split()[0].decode(), "stress FREEZE digest")
    need(data[S + "stress/twin.py"] == data[S + "twin.py"] and data[S + "stress/worlds.py"] == data[S + "worlds.py"]
         and data[S + "stress/estimators.py"] == data[S + "estimators.py"], "stress copies of frozen files differ")
    need(not any(r.endswith("final_cases.csv") for r in data), "the one-shot final case table must not be shipped")
    # 2. headline recomputed from the 320 saved per-case rows
    rows = rows_of(data, "evidence/repro_cases.csv")
    need(len(rows) == 320 and {r["arm"] for r in rows} == {"none", "bank V3"} and {r["phase"] for r in rows} == {"hold early"},
         "unexpected row set")
    cases = {}
    for r in rows:
        cases.setdefault((r["world"], r["prog"]), {})[r["arm"]] = {k: float(r[k]) for k in ("D3", "X", "Y", "Z")}
    need(len(cases) == 160 and all(set(v) == {"none", "bank V3"} for v in cases.values()), "cases are not paired")
    need(len({w for w, _ in cases}) == 40 and all(sum(1 for k in cases if k[0] == w) == 4 for w, _ in cases), "40 worlds x 4 programmes")
    base, corr = per_world(rows, "none", "D3"), per_world(rows, "bank V3", "D3")
    base_mean, corr_mean = sum(base.values()) / 40, sum(corr.values()) / 40
    rec = jload(data, "evidence/repro.json")
    close(base_mean, rec["uncorrected_mean_ci"][0], 1e-9, "baseline mean")
    close(corr_mean, rec["corrected_mean_ci"][0], 1e-9, "corrected mean")
    need((round(base_mean, 1), round(corr_mean, 2)) == (108.0, 6.31), "headline is not 108.0 -> 6.31 nm")
    levels = jload(data, "evidence/final_summary.json")["levels_D3_nm"]["temperature|hold early"]
    need((round(base_mean, 3), round(corr_mean, 3)) == (levels["none"]["mean"], levels["bank V3"]["mean"]), "summary mean")
    lo_b, hi_b = bootstrap_ci(list(base.values()))
    lo_c, hi_c = bootstrap_ci(list(corr.values()))
    close(lo_b, rec["uncorrected_mean_ci"][1], 0.5, "baseline CI low"); close(hi_b, rec["uncorrected_mean_ci"][2], 0.5, "baseline CI high")
    close(lo_c, rec["corrected_mean_ci"][1], 0.1, "corrected CI low"); close(hi_c, rec["corrected_mean_ci"][2], 0.1, "corrected CI high")
    better = sum(v["bank V3"]["D3"] < v["none"]["D3"] for v in cases.values())
    need(better == 160, "paired wins")
    h1 = jload(data, "evidence/final_verdicts.json")["H1 vs none"]
    close(corr_mean - base_mean, h1["mean"], 1e-9, "H1 vs none mean difference")
    need((better, h1["better"], h1["worse"]) == (160, 160, 0), "H1 vs none counts")
    axes = jload(data, "evidence/final_summary.json")["temperature_hold_early_by_axis"]
    axis_line = []
    for ax in "XYZ":
        n_, c_ = (sum(per_world(rows, a, ax).values()) / 40 for a in ("none", "bank V3"))
        need((round(n_, 3), round(c_, 3)) == (axes[ax]["none_mean"], axes[ax]["bank_mean"]), "axis " + ax)
        wins = sum(v["bank V3"][ax] < v["none"][ax] for v in cases.values())
        need(wins == axes[ax]["vs_none"]["better"], "axis wins " + ax)
        axis_line.append("%s %.1f->%.2f (%d/160 better)" % (ax, n_, c_, wins))
    # 3. recorded aggregates (rows for these were not saved in the public tree): consistency and counts
    final = jload(data, "evidence/final_summary.json")
    for phase, block in final["levels_D3_nm"].items():
        for arm, v in block.items():
            need(v["lo"] <= v["mean"] <= v["hi"], "interval order %s %s" % (phase, arm))
    early = final["levels_D3_nm"]["temperature|hold early"]
    need([round(early[k]["mean"]) for k in ("kalman nominal", "rate before", "instant V3")] + [round(early["old two-lag P1"]["mean"], 1)] == [207, 825, 48, 24.2],
         "baseline methods in the saved summary")
    late = final["late_hold_checks"]
    need((late["worse_than_none"], late["n"], late["bank_vs_rate_ends"]["worse"]) == (10, 160, 144), "late-hold counts")
    verdicts = jload(data, "evidence/final_verdicts.json")
    failed = sorted(k for k, v in verdicts.items() if "pass" in v and not v["pass"])
    need(failed == ["H2 V3 vs P3", "H6 tracked before, vs sensors only"], "failed pre-registered claims: " + repr(failed))
    stress = jload(data, "evidence/stress_final_summary.json")
    names = [k for k in stress if not k.startswith("_")]
    words = [stress[k]["word"] for k in names[:22]]
    counts = (words.count("HOLDS"), words.count("DEGRADES"), words.count("BREAKS"))
    need(counts == (17, 4, 1), "stress verdict counts %r" % (counts,))
    need(stress["_gate"]["valid"] and all(stress[k]["n_cases"] == 160 for k in names), "stress gate")
    lag40 = next(stress[k] for k in names if k.startswith("Z3a"))
    all60 = next(stress[k] for k in names if k.startswith("L2a"))
    need(lag40["word"] == "BREAKS" and all60["word"] == "BREAKS" and all60["C"][0] > all60["U"][0], "breaking cases")
    lines = [
        "2.10 thermal-drift twin: SIMULATION ONLY, no instrument data, no new run of final.py or stress final.",
        "Baseline (no correction) %.1f nm vs sensors-only bank V3 %.2f nm mean 3D drift, 40 simulated instruments x 4 early temperature holds."
        % (base_mean, corr_mean),
        "Bootstrap re-estimate (stdlib, seed 0): baseline [%.1f, %.1f], corrected [%.2f, %.2f]; recorded [%.1f, %.1f], [%.2f, %.2f]."
        % (lo_b, hi_b, lo_c, hi_c, rec["uncorrected_mean_ci"][1], rec["uncorrected_mean_ci"][2], rec["corrected_mean_ci"][1], rec["corrected_mean_ci"][2]),
        "Per axis, none->bank: " + "; ".join(axis_line),
        "Limits from saved aggregates: at +15 min sensors worsened %d/160 cases and lost to the end-point line in %d/160; "
        "pre-registered claims that failed: %s; stress words HOLDS/DEGRADES/BREAKS = %d/%d/%d of 22; main-sensor lag 40 s after calibration and all sensors lagging 60 s break the method (%.0f and %.0f nm vs %.0f uncorrected)."
        % (late["worse_than_none"], late["bank_vs_rate_ends"]["worse"], ", ".join(failed), counts[0], counts[1], counts[2],
           lag40["C"][0], all60["C"][0], all60["U"][0]),
        "Not recomputable here: per-case rows of the one-shot frozen final run (never shipped; final_cases.csv is not in the public tree), the confidence intervals of the other methods, and the 22 stress cases (saved summaries only).",
    ]
    return dict(
        scope="saved rows reproduce the 108.0 -> 6.31 nm headline; pinned solver tree a43547a matches; nothing was resimulated",
        counts=["%d per-case rows" % len(rows), "160 paired cases", "40 simulated instruments", "%d/160 cases improved" % better,
                "%d solver files in git tree" % sum(1 for r in data if r.startswith("solver/")), "22 stress verdicts"],
        lines=lines)


def main():
    try:
        data = load_verified()
        for prefix, tree in TREES.items():
            need(git_tree(data, prefix) == tree, "git tree of %s/ is not %s" % (prefix, tree))
        report = run(data)
    except (Fail, OSError, KeyError, ValueError, IndexError, ZeroDivisionError, UnicodeDecodeError) as err:
        print("FAIL %s: %s" % (TASK, err), file=sys.stderr)
        return 1
    me = sha256(Path(__file__).resolve().read_bytes())
    for line in report["lines"]:
        print(line)
    print("PASS %s: %s" % (TASK, report["scope"]))
    print("counts: " + "; ".join(report["counts"]))
    print("verified %d files, replay.py sha256 %s" % (len(MANIFEST), me))
    return 0


if __name__ == "__main__":
    sys.exit(main())
