import json
from pathlib import Path
from collections import Counter
import numpy as np
from evaluation import baseline, metrics, row_container

root = Path("tip_work/data")
val = root / "gated/val"
tau = 0.5000257179162494  # participant README example, fixed before scoring
pred = {}
for entry in json.loads((val / "manifest.json").read_text())[:20]:
    with row_container.open_rows(val / entry["file"], entry) as stream:
        detector = baseline.BaselineDetector(stream.info)
        trigger = -1
        for _ in range(stream.shape[0]):
            y, a, b = stream.next_line()
            p, _ = stream.submit(y, detector.step(y, a, b))
            if p >= tau and trigger < 0:
                trigger = y
        pred[entry["scan_id"]] = (trigger, stream.shape[0])

truth = json.loads((root / "release/val/manifest_val.json").read_text())
delays, alarms, outcomes = [], [], Counter()
for row in truth:
    if row["scan_id"] not in pred:
        continue
    trigger, n = pred[row["scan_id"]]
    if row["degradation_class"] == 0:
        alarms.append(trigger >= 0)
    else:
        delay, outcome = metrics.latency(trigger, row["onset_line"], n)
        delays.append(delay)
        outcomes[outcome] += 1
assert len(delays)+len(alarms) == len(pred)
print(f"val={len(pred)} tau={tau} false_alarms={sum(alarms)}/{len(alarms)}",
      f"valid={outcomes['valid']} premature={outcomes['premature']} missed={outcomes['missed']}",
      f"penalized_lines_mean={np.mean(delays):.3f} median={np.median(delays):.1f}")
