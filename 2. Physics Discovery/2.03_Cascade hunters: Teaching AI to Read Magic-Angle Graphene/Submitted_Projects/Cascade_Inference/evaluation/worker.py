"""Isolated prediction interpreter. Never import method code in the evaluator."""
import ctypes
import io
import json
import os
from pathlib import Path
import platform
import struct
import sys


def restrict(paths):
    # Linux Landlock ABI 4+ (x86_64). Handle all ABI 4 FS and TCP rights.
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Prediction requires Linux x86_64 with Landlock")
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(value):
        if value < 0:
            raise OSError(ctypes.get_errno(), "Landlock setup failed")
        return value

    if checked(libc.syscall(444, 0, 0, 1)) < 4:
        raise RuntimeError("Landlock ABI 4 required")
    rules = struct.pack("=QQ", (1 << 15) - 1, 3)
    fd = checked(libc.syscall(444, rules, len(rules), 0))
    for path in paths:
        handle = os.open(path, os.O_PATH)
        access = 4 | (8 if path.is_dir() else 0)  # read file / enumerate directory
        rule = struct.pack("=Qi", access, handle)
        checked(libc.syscall(445, fd, 1, rule, 0))
        os.close(handle)
    checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    checked(libc.syscall(446, fd, 0))
    os.close(fd)


def main():
    method, seed = sys.argv[1:]
    source = sys.stdin.buffer
    config = json.loads(source.readline())
    root = Path(__file__).resolve().parents[1]
    folder = Path.cwd()
    paths = [Path("/usr/lib"), Path(sys.prefix) / "lib",
             Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory"]
    if method != "baseline":
        paths.append(folder)
    files = {name: root / "artifacts" / method / name for name in config.pop("files", {})}
    restrict(paths + list(files.values()))

    import numpy as np
    if method == "baseline":
        from cascade_hunters.baseline import Baseline
        model = Baseline()

        def predict(sample):
            p = model.predict(sample["didv"], sample["gate"])
            return {k: p[k] for k in ("theta", "eps", "w0w1")}
    else:
        sys.path.insert(0, str(folder))
        from method import build
        predict = build(config, int(seed), files)

    source = io.BytesIO(source.read())
    while source.read(1) == b"+":
        sample = {}
        for field in ("bias", "gate", "didv", "current"):
            array = np.load(source, allow_pickle=False)
            array.flags.writeable = False
            sample[field] = array
        print(json.dumps(predict(sample), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
