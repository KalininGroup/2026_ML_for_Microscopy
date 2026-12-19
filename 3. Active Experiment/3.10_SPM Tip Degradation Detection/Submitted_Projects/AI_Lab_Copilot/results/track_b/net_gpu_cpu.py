"""Do the free-shape maps logged in a recording (GPU, every line) equal the CPU answer on the same recorded lines?

    conda run -n microhack python results/track_b/net_gpu_cpu.py <run folder>

Replays the logged LineRecords through `LiveFreeShape` on the CPU (every 16 lines) and compares with the logged maps of the same lines:
largest height difference, and the tip error against the truth of both.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import copilot.official.scoring  # noqa: E402,F401
import numpy as np  # noqa: E402

from copilot import contracts as c  # noqa: E402
from copilot.learned.free_shape import LiveFreeShape  # noqa: E402
from copilot.log import read_log  # noqa: E402
from copilot.viewer.tip_compare import read_truth, tip_error_nm  # noqa: E402

run = Path(sys.argv[1]) / "session"
records = read_log(run / "scan_000.jsonl")
truth = read_truth(run / "truth_000.json")
logged = {m.line: m for m in records if isinstance(m, c.TipMap)}
live, worst, rows = LiveFreeShape(device="cpu"), 0.0, []
for rec in records:
    if isinstance(rec, c.LineRecord):
        m = live.step(rec)
        if m is not None and m.line in logged:
            g = logged[m.line]
            worst = max(worst, float(np.abs(m.kernel - g.kernel).max()))
            tip = truth.tip(m.line)
            rows.append((m.line, tip_error_nm(m, tip, 1.0, truth.depth_nm), tip_error_nm(g, tip, 1.0, truth.depth_nm)))
for line, cpu, gpu in rows[::4]:
    print(f"line {line}: tip error CPU {cpu:.3f} nm, GPU {gpu:.3f} nm")
print(f"{len(rows)} maps compared, largest height difference {worst:.4f} nm, largest difference of the tip error "
      f"{max(abs(a - b) for _, a, b in rows):.4f} nm")
assert rows and worst < 0.05
print("all checks passed")
