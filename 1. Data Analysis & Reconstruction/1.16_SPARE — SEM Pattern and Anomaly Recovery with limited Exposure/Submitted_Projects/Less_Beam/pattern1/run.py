"""SPARE submission: starter-compatible runner with model-based reconstruction and defect detection.

Same interface as the starter:  python run.py --inputs /path/to/inputs.json --output prediction.zip
Reads   <inputs dir>/frames/<setting>/<field>.npy   (stack of the frames you declared)
Writes  images/<field>.npy (float32) and submission.json {frames_by_setting, defects{field:[[x,y],...]}}
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from fallback import noise_sigma
from pipeline import reconstruct


def run(inputs, output):
    manifest = json.loads(inputs.read_text(encoding="utf-8"))
    declared = {s: list(v) for s, v in manifest["frame_ids"].items() if len(v)}
    counts = {setting: len(slots) for setting, slots in declared.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        defects = {}
        for field in manifest["cases"]:
            frames, sigmas = [], []
            for setting in counts:
                stack = np.load(inputs.parent / "frames" / setting / f"{field}.npy", allow_pickle=False)
                if stack.ndim == 2:
                    stack = stack[None]
                for f in stack.astype(np.float64):
                    frames.append(f)
                    sigmas.append(noise_sigma(f))          # per-frame noise -> correct voltage weighting
            image, found = reconstruct(frames, sigmas)
            buffer = BytesIO()
            np.save(buffer, np.ascontiguousarray(image, dtype=np.float32), allow_pickle=False)
            archive.writestr(f"images/{field}.npy", buffer.getvalue())
            defects[field] = [[int(round(d["x"])), int(round(d["y"]))] for d in found]
        archive.writestr("submission.json", json.dumps({"frames_by_setting": counts, "defects": defects}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    run(options.inputs, options.output)
