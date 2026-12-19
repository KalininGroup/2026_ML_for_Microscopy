"""Stream of numeric arrays only. No observation paths, IDs, answers or levels."""
import io
import json
import sys
from pathlib import Path
import numpy as np
from library import open_bank, check
from matcher import Matcher


def validate(x, gate, bias):
    check(gate.ndim == bias.ndim == 1 and x.shape == (len(bias), len(gate)), 'Layout')
    check(all(np.isfinite(a).all() for a in (x, gate, bias)), 'Nonfinite')
    check(np.all(np.diff(gate) > 0) and np.all(np.diff(bias) > 0), 'Axes')


def main(mode, bank, n):
    open_bank(Path(bank))
    model = Matcher(mode)
    for _ in range(int(n)):
        arrays = [np.load(io.BytesIO(sys.stdin.buffer.read(int.from_bytes(
                    sys.stdin.buffer.read(8), "little"))), allow_pickle=False).astype(float)
                  for _ in range(3)]
        validate(*arrays)
        choice, diagnostics = model.predict(*arrays)
        print(json.dumps(dict(choice=choice, **diagnostics), allow_nan=False), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
