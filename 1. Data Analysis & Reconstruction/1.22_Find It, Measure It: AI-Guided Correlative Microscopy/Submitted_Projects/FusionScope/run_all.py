"""Run the three sample pipelines (brass ~8 min, polymer ~6 min, wire ~6 min), then the deep dives (~3 min)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
import os
data = Path(os.environ.get("FS122_DATA") or HERE.resolve() / "data").expanduser().resolve()
os.environ["FS122_DATA"] = str(data)
os.environ.setdefault("PYTHONUTF8", "1")
if not all((data / sample / "data").is_dir() for sample in ("brass","polymer","wire")):
    sys.exit(f"Missing exported data under {data}. See README.md for extraction and FS122_DATA.")
for script in ("run_brass.py", "run_polymer.py", "run_wire.py", "run_brass_pit.py", "run_polymer_mech.py", "run_recommendations.py"):
    if script == "run_polymer_mech.py" and not (data / "native" / "Hackathon 7.0.fsexp").is_file():
        print("Skipping native mechanics and follow-up recommendations. Their published results are unchanged.")
        break
    print(f"==== {script}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE)
    if r.returncode:
        sys.exit(f"{script} failed ({r.returncode})")
print("all done: see results/ and REPORT.md")
