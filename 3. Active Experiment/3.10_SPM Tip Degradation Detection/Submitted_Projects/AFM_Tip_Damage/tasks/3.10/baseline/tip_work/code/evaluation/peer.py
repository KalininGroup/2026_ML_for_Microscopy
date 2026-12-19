"""Detector-side stdio adapter. The organizer owns the other end of the pipes."""

from contextlib import contextmanager
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import harness

PREDICTION = struct.Struct("<I6d")
OUTPUTS = ("tip_radius_per_line", "surface")


def read_exact(reader, size):
    data = reader.read(size)
    if len(data) != size:
        raise harness.ProtocolError("incomplete message from peer")
    return data


class PipeDetector:
    def __init__(self, process, info):
        self.reader, self.writer = process.stdout, process.stdin
        self.shape = info["n_lines"], info["n_columns"]
        self.writer.write(json.dumps(info, allow_nan=False).encode() + b"\n")
        self.writer.flush()

    def step(self, y, trace, retrace):
        for row in (trace, retrace):
            self.writer.write(np.asarray(row, dtype="<f4").tobytes())
        self.writer.flush()
        received, p_deg, *probs = PREDICTION.unpack(read_exact(self.reader, PREDICTION.size))
        if received != y:
            raise harness.ProtocolError(f"expected prediction for row {y}, received {received}")
        return p_deg, probs

    def finalize(self):
        mask = read_exact(self.reader, 1)[0]
        if mask > 3:
            raise harness.ProtocolError("invalid reconstruction flags")
        outputs = {}
        for index, (name, shape) in enumerate(zip(OUTPUTS, (self.shape[:1], self.shape))):
            if mask & (1 << index):
                data = read_exact(self.reader, 4 * int(np.prod(shape)))
                outputs[name] = np.frombuffer(data, dtype="<f4").reshape(shape)
        return outputs


@contextmanager
def connected_detector(command, info):
    """command is an organizer-configured transport to an isolated worker."""
    process = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        yield PipeDetector(process, info)
        process.stdin.close()
        if process.wait(timeout=30):
            raise harness.ProtocolError("detector worker exited unsuccessfully")
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


def serve_detector(factory, reader, writer):
    info = json.loads(reader.readline(65536))
    ny, nx = info["n_lines"], info["n_columns"]
    detector = factory(info)
    for y in range(ny):
        rows = [np.frombuffer(read_exact(reader, nx * 4), dtype="<f4").copy() for _ in range(2)]
        for row in rows:
            row.flags.writeable = False
        p_deg, probs = harness._checked_step(detector.step(y, *rows), y)
        writer.write(PREDICTION.pack(y, p_deg, *probs))
        writer.flush()
    outputs = harness._checked_outputs(getattr(detector, "finalize", lambda: None)(), (ny, nx))
    writer.write(bytes([sum(1 << i for i, name in enumerate(OUTPUTS) if name in outputs)]))
    for name in OUTPUTS:
        if name in outputs:
            writer.write(outputs[name].astype("<f4", copy=False).tobytes())
    writer.flush()


if __name__ == "__main__":
    import argparse
    from evaluation.score import load_factory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", required=True)
    args = parser.parse_args()
    # Reserve stdout for protocol bytes even if detector setup or step prints.
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr
    serve_detector(load_factory(args.detector), sys.stdin.buffer, wire)
