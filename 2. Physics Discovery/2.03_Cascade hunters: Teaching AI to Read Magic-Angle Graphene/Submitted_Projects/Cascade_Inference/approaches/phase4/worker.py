"""No sample keys, identifiers, parent paths or answers on the input channel."""
import io
import json
from pathlib import Path
import os
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    folder = Path.cwd()
    sys.path.insert(0, str(root))
    from evaluation.worker import restrict
    sys.path.pop(0)
    artifact = root / "artifacts/a4/direct_s31.npz"
    restrict([Path("/usr/lib"), Path(sys.prefix) / "lib", folder, artifact,
              Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory"])
    # Prove denial with directory opens. No experimental or test files are probed.
    for forbidden in (root / "data", root / "runs", root / "notes", root / "configs"):
        try:
            fd = os.open(forbidden, os.O_RDONLY)
        except PermissionError:
            continue
        os.close(fd)
        raise RuntimeError("Missing isolation")
    sys.path[:0] = [str(folder), str(folder / "approaches/a3")]
    import numpy as np
    from approaches.phase4.diagnostics import Diagnostics
    from approaches.phase4.matching import Study

    request = json.loads(sys.stdin.buffer.readline())
    full = request["full"]
    study = Study(request["cfg"], full)
    diagnostics = Diagnostics(request["a3"], artifact)
    source = io.BytesIO(sys.stdin.buffer.read())
    while marker := source.read(1):
        if marker != b"+":
            raise ValueError("Unexpected payload")
        sample = {}
        for key in ("bias", "gate", "didv"):
            a = np.load(source, allow_pickle=False)
            if a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError("Invalid physical field")
            a.flags.writeable = False
            sample[key] = a
        row = {"matching": study.evaluate(sample, full), **diagnostics.evaluate(sample)}
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
