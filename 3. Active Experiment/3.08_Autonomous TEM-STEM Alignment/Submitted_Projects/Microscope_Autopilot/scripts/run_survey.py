"""Run the WP09 survey live on the TEM twin.

    .venv\\Scripts\\python.exe scripts\\run_survey.py
Acquires a 3x3 grid with alternating defocus, triages each tile (unclear tiles go to
the vision judge), saves docs/figures/survey_mosaic.png and survey_overlay.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.ledger import Ledger, summarize, read  # noqa: E402
from autopilot.router import Router  # noqa: E402
from autopilot.survey.survey import run_survey  # noqa: E402
from autopilot.survey.triage import counts_by_model  # noqa: E402

KIT = Path(__file__).resolve().parents[1] / "vendor" / "TEM-view-hackathon-2026" / "kit"


def main() -> int:
    config.api_key()
    sys.path.insert(0, str(KIT))
    import temview_kit as tk

    tem = tk.connect()
    tem.set(mode="tem", specimen="au", kV=200, defocus_nm=-60, fov_nm=8)
    from autopilot.instruments.tem import TemViewScope

    scope = TemViewScope(tem)
    ledger = Ledger(Path("runs") / "ledger-survey.jsonl")
    router = Router(ledger, run_id="survey")
    out = run_survey(
        router, scope,
        rows=3, cols=3, step_x_nm=8.0, step_y_nm=8.0, pixel_nm=8.0 / 224.0,
        focus_offsets_nm=[0.0, 800.0], base_defocus_nm=-60.0,
        out_dir="docs/figures", board="survey-tem",
    )
    tem.close()
    print(json.dumps({
        "tiles": out["tiles"],
        "mosaic": out["mosaic"],
        "overlay": out["overlay"],
        "counts_by_served_model": counts_by_model(out["results"]),
        "results": out["results"],
        "ledger_summary": summarize(read(ledger.path)),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
