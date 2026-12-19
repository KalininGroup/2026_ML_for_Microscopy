"""Build a self-contained submission file from the tested package code and a checkpoint.

The challenge wants one Python file that imports only numpy, scipy, scikit-image, torch or
jax. Instead of maintaining a second copy by hand, this script concatenates the
sources of ``aberrations``, ``model``, ``controller`` and ``temfocus`` and embeds the weights (float16,
zlib, base64), because the challenge scores one file.

    .venv/bin/python scripts/build_submission.py runs/v1/model.pt outputs/align.py

The output folder is git-ignored (the file contains model weights).
"""

from __future__ import annotations

import argparse
import base64
import io
import re
import zlib
from pathlib import Path

import numpy as np

from tem_align import provenance

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tem_align"
MODULES = ("aberrations", "model", "controller", "temfocus")

HEADER = '''"""Submission for challenge 3.8 (automatic alignment), Machine Learning for Microscopy Hackathon 3.

Author: Bashir Kazimi (Forschungszentrum Jülich). License: MIT.
GENERATED FILE: built by scripts/build_submission.py of michack3-tem-align at commit
{commit} from src/tem_align/{{aberrations,model,controller,temfocus}}.py and the checkpoint
{checkpoint}. Edit the package, not this file.

corrector-ronch: a CNN estimates the residual aberrations (C1, C3, A1, B2, A2, A3) from five
Ronchigrams at defocus offsets; the estimate is subtracted from the knobs; repeat. The setting
the estimator judged best is kept.
tem-focus-stig: {tem_note}
"""
from __future__ import annotations

import base64
import io
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
import torch
from torch import nn

# The scorer loads this file without registering it in sys.modules, which dataclasses need
# when annotations are strings (they look the module up to resolve them).
import sys
import types

sys.modules.setdefault(__name__, types.ModuleType(__name__))
'''

FOOTER = '''

# ---------------------------------------------------------------------------- entry point
_ESTIMATOR = None


def _estimator():
    global _ESTIMATOR
    if _ESTIMATOR is None:
        raw = np.load(io.BytesIO(zlib.decompress(base64.b64decode(_WEIGHTS))))
        state = {{k: torch.from_numpy(raw[k].astype(np.float32) if raw[k].dtype == np.float16 else raw[k]) for k in raw.files}}
        model = RonchNet(frames={frames}, width={width}, size={size}, input_bin={input_bin})
        model.load_state_dict(state)
        model.eval()
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

        def estimate(stack):
            frames = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))[None]
            return model.predict(frames)[0].numpy()

        _ESTIMATOR = estimate
    return _ESTIMATOR


def align(tem, task):
    if task["id"] == "corrector-ronch":
        tune(tem, _estimator(), LoopConfig(budget=int(task.get("budget", 150)){loop_args}))
    elif task["id"] == "tem-focus-stig":
        focus_and_stigmate(tem, task["target"]["df_true_nm"])
'''


def strip_module(source: str) -> str:
    """Drop the module docstring's imports that the header already provides."""
    lines = []
    for line in source.splitlines():
        if re.match(r"^(from __future__|import |from (tem_align|collections|dataclasses|typing|torch)\b)", line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    # multi-line "from tem_align... import (" blocks
    return re.sub(r"\nfrom tem_align[^\n]*\(\n(?:[^\n]*\n)*?\)\n", "\n", text)


def embed(state_dict: dict) -> str:
    buffer = io.BytesIO()
    arrays = {}
    for key, value in state_dict.items():
        array = value.cpu().numpy()
        arrays[key] = array.astype(np.float16) if array.dtype == np.float32 else array
    np.savez(buffer, **arrays)
    return base64.b64encode(zlib.compress(buffer.getvalue(), 9)).decode()


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--stop-error", type=float, default=0.3)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    parts = [HEADER.format(commit=provenance.git_sha(provenance.REPO_ROOT), checkpoint=args.checkpoint,
                           tem_note="the hidden defocus offset from several CTF fits at known knob steps, minus the fit's measured bias; astigmatism from the same fits.")]
    for name in MODULES:
        source = (PACKAGE / f"{name}.py").read_text()
        body = source.split('"""', 2)[2]  # without the module docstring
        parts.append(f"\n# ---------------------------------------------------------------------------- {name}.py\n")
        parts.append(strip_module(body))
    parts.append(f'\n\n_WEIGHTS = "{embed(saved["state_dict"])}"\n')
    loop_args = f", gain={args.gain}, stop_error={args.stop_error}"
    if saved.get("offsets_nm"):
        loop_args += f", offsets_nm={tuple(saved['offsets_nm'])}"
    parts.append(FOOTER.format(frames=saved["frames"], width=saved["width"], size=saved["size"],
                               input_bin=saved.get("input_bin", 1), loop_args=loop_args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(parts))
    # Load it exactly as the kit's evaluate.py does: fail here, not on the scoring machine.
    import importlib.util

    spec = importlib.util.spec_from_file_location("submission", str(args.out))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "align", None)):
        raise SystemExit("the built file has no align(tem, task)")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
