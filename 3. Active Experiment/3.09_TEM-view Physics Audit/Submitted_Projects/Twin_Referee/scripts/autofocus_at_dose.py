"""The organisers' autofocus example, unchanged, at a chosen dose. A submission for their own scorer:

    cd external/TEM-view-hackathon-2026/challenges/02-auto-alignment
    DOSE=0.5 python evaluate.py ../../../../scripts/autofocus_at_dose.py --task tem-focus-stig --seeds 1-10

TEMVIEW_ROOT decides which twin is used. `python -m twin_referee build --twin repaired` prints the folder of the repaired one.
"""
import importlib.util
import os
from pathlib import Path

kit = Path(os.environ.get("TEMVIEW_KIT", Path(__file__).resolve().parents[1] / "external" / "TEM-view-hackathon-2026"))
spec = importlib.util.spec_from_file_location("baseline", kit / "challenges" / "02-auto-alignment" / "baseline_submission.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def align(tem, task):
    tem.set(dose=float(os.environ.get("DOSE", 400)), realistic=True)
    baseline.align(tem, task)
