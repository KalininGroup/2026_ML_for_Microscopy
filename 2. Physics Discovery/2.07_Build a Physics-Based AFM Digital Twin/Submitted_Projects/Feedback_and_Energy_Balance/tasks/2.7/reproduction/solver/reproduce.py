# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Rebuild every number and figure of task 2.7 (SIMULATION ONLY: nothing was tested on a real instrument).

    uv run reproduce.py            # about 3 minutes on a laptop (or: python3 reproduce.py with numpy, scipy, matplotlib installed)
    uv run reproduce.py --page     # also rebuild page/afm_twin.html (adds the 8 tapping images, about 6 more minutes)

Steps: compile the two C kernels (needs a C compiler; contact mode falls back to pure Python without one), unit tests, contact and tapping
known-answer checks, post-hoc follow-ups of the two failed checks, one-setting-at-a-time trends against formulas, comparison with published
results, figures, and (if node is installed) the check that the page physics agrees with the Python twin.
Writes results/*.json, results/*.png, results/results.sha256 and prints a pass/fail table. Failures stay in the table.
NOT rerun here (stored, see diagnosis/README.md): the two diagnosis tests, which failed."""
import hashlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "2")
t0 = time.time()
def run(args, name, fatal=True):
    t = time.time(); r = subprocess.run([sys.executable]+args, cwd=HERE, capture_output=True, text=True)
    print("%-34s %s  %4.0f s" % (name, "ok" if r.returncode == 0 else "FAILED", time.time()-t), flush=True)
    if r.returncode and fatal: print(r.stdout[-1500:], r.stderr[-2500:]); sys.exit(1)
    return r
sys.path.insert(0, HERE)
import afm_twin
from afm_twin import _native
print("contact backend: %s%s" % (afm_twin.backend, "" if afm_twin.backend == "c" else "  (no C compiler: %s)" % _native.LAST_ERROR.get("contact")))
tl = _native.load("tapping"); print("tapping kernel: %s" % ("compiled" if tl is not None else "NOT available (%s); tapping steps are skipped" % _native.LAST_ERROR.get("tapping")))
r = subprocess.run([sys.executable, "-m", "unittest", "discover", os.path.join(HERE, "tests")], cwd=HERE, capture_output=True, text=True); tests_ok = r.returncode == 0
print("%-34s %s" % ("unit tests", "ok" if tests_ok else "FAILED\n"+r.stderr[-1500:]), flush=True)
run(["scripts/checks_contact.py"], "contact spot checks")
if tl is not None:
    run(["scripts/checks_tapping.py"], "tapping known-answer checks"); run(["scripts/checks_tapping_posthoc.py"], "tapping post-hoc (T3, T4)"); run(["scripts/checks_energy_posthoc.py"], "energy balance, fine steps")
    run(["scripts/trends.py"], "trends against formulas"); run(["scripts/compare_literature.py"], "comparison with published results"); run(["scripts/compare_literature.py", "0.3"], "  same, first assumption (a0 0.3 nm)")
    if "--page" in sys.argv: run(["page/build_html.py"], "page (with tapping images)")
    run(["page/page_agreement.py"], "page vs Python agreement", fatal=False); run(["scripts/figs.py"], "figures")
def _j(n): return json.load(open(os.path.join(RES, n+".json"))) if os.path.exists(os.path.join(RES, n+".json")) else None
summ = {}   # written before the before/after comparisons, which read it
_t = _j("checks_tapping")
if _t: summ.update({k: v["pass"] for k, v in _t.items() if isinstance(v, dict) and "pass" in v})
for n in ("trends_contact", "trends_tapping"):
    _d = _j(n)
    if _d: summ.update({k: v["pass"] for k, v in _d.items() if isinstance(v, dict) and "pass" in v})
if _j("page_agreement"): summ["page_agreement"] = _j("page_agreement")["pass"]
if _j("checks_contact"): summ["checks_contact"] = _j("checks_contact")["pass"]
json.dump(summ, open(os.path.join(RES, "summary_pass_fail.json"), "w"), indent=1)
if os.path.isdir(os.path.join(RES, "before_review_fixes")) and os.path.isdir(os.path.join(RES, "before_energy_fix")) and tl is not None:
    run(["scripts/compare_before_after.py"], "before/after the review fixes (stored runs)"); run(["scripts/compare_before_after.py", "before_energy_fix", ".", "before_after_energy_fix.json"], "before/after the energy fix (stored -> now)")
if tl is not None: run(["independent_check/run_check.py"], "independent scipy check (energy, stiff case)", fatal=False)
ld = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k not in ("wall_s", "js_ms")}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
names = ["checks_contact", "checks_tapping", "checks_tapping_posthoc", "checks_energy_posthoc", "trends_contact", "trends_tapping", "compare_literature", "compare_literature_a0_0.3", "page_agreement", "before_after", "before_after_energy_fix"]
allres = strip({n: ld(n+".json") for n in names}); allres["unit_tests_ok"] = tests_ok
s = json.dumps(allres, sort_keys=True, indent=1); h = hashlib.sha256(s.encode()).hexdigest(); open(os.path.join(RES, "results.json"), "w").write(s); open(os.path.join(RES, "results.sha256"), "w").write(h+"\n")
print("\npass/fail (written criteria, failures kept):"); [print("  %-16s %s" % (k, "pass" if v else "FAIL")) for k, v in summ.items()]
print("failed: %s" % ", ".join(k for k, v in summ.items() if not v)); print("results sha256", h); print("total %.0f s" % (time.time()-t0))
st = os.path.join(HERE, "diagnosis", "results"); 
if os.path.isdir(st): print("\nStored diagnosis verdicts (not rerun): one scan FAILED (diag 68.8 %, nothing-wrong left alone 30 %); two scans FAILED (76.1 %, 43 %). See diagnosis/README.md.")
