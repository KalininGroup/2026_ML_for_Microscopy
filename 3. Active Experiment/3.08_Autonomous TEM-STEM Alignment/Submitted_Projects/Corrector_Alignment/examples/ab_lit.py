# repeat agent_afm_lit with and without Valency and put the scores side by side
#   uv run python examples/ab_lit.py 5      5 runs of each mode, alternating, then the table
#   uv run python examples/ab_lit.py 0      just rebuild the table from every afm-lit/afm-nolit run in runs/
# each run is its own process so nothing carries over between runs (except the valency cache)
import sys, os, json, glob, subprocess, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
for i in range(n):
    for mode in ["lit", "nolit"]:
        print(f"\n===== run {i+1}/{n}, {mode} =====")
        subprocess.run([sys.executable, "examples/agent_afm_lit.py", mode])

rows = []
for p in sorted(glob.glob("runs/*-afm-*/score.json")):
    s = json.load(open(p))
    s["run"] = os.path.basename(os.path.dirname(p))
    rows.append(s)

cols = ["run", "mode", "instrument_measurements", "literature_calls", "I", "mismatch_nm", "valency_calls_billed"]
with open("runs/ab_lit.csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for s in rows:
        f.write(",".join(str(s.get(c, "")) for c in cols) + "\n")

print(f"\n{len(rows)} runs -> runs/ab_lit.csv")
for mode in ["lit", "nolit"]:
    r = [s for s in rows if s["mode"] == mode]
    done = [s for s in r if "mismatch_nm" in s]
    if not r:
        continue
    meas = [s["instrument_measurements"] for s in r]
    print(f"{mode:6s} runs {len(r)}, committed {len(done)}, measurements median {statistics.median(meas)} "
          f"(range {min(meas)}-{max(meas)})", end="")
    if done:
        print(f", mismatch median {statistics.median(s['mismatch_nm'] for s in done):.3f} nm", end="")
    print()
