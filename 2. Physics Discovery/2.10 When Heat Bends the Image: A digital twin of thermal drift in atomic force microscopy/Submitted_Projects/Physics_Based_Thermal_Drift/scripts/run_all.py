"""Run every experiment in order (the Claude agent uses cached runs unless --llm is given)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
steps = ["01_twin_demo.py", "02_calibrate_validate.py", "03_correct_forecast.py", "05_inverse_design.py",
         "06_prospective_scan.py", "04_agent.py", "07_key_numbers.py", "08_summary_figure.py"]
extra = ["--llm"] if "--llm" in sys.argv else []
for s in steps:
    print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, str(ROOT / s)] + (extra if s.startswith("04") else []), check=True)
