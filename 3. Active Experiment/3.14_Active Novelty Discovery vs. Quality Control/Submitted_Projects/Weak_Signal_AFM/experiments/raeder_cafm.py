"""Read numeric measurements from the versioned Ræder workbook. No archive code is executed."""

import hashlib
import io
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

NAME = "Raeder_cAFM"
SHA = "27558341dee36048f06a0d1f963307a5a425d9908ea82054a7dc573e307d5e01"
URL = "https://zenodo.org/api/records/3349731/files/trygvrad/RNN-on-C-AFM-data-1.0.zip/content"
BOOK = "trygvrad-RNN-on-C-AFM-data-6988888/_I_(BV)_1 (1).xls"


def verify(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Wrong data archive. Require Zenodo 3349731, release 1.0.")
    return raw


def read_sheet(raw):
    with ZipFile(io.BytesIO(verify(raw))) as archive:
        book = archive.read(BOOK)
    # This release has an OOXML workbook, despite its .xls suffix.
    with ZipFile(io.BytesIO(book)) as workbook:
        headers = re.findall(b"<t>([^<]+)</t>", workbook.read("xl/sharedStrings.xml"))
        expected = [
            f"{prefix}{i}".encode()
            for i in range(1600)
            for prefix in ("XF", "YF", "XB", "YB")
        ]
        if headers != expected:
            raise ValueError("Unexpected channel order")
        data = np.empty((602, 6400), float)
        with workbook.open("xl/worksheets/sheet1.xml") as stream:
            carry = b""
            i = 0
            while chunk := stream.read(1 << 20):
                rows = (carry + chunk).split(b"</row>")
                carry = rows.pop()
                for row in rows:
                    values = np.fromstring(
                        b" ".join(re.findall(b"<v>([^<]+)</v>", row)), float, sep=" "
                    )
                    if len(values) != 6400 or not np.isfinite(values).all():
                        raise ValueError("Missing workbook value")
                    data[i] = values
                    i += 1
        if i != 602 or not np.array_equal(data[0], np.arange(6400)):
            raise ValueError("Table headers or size changed")
        return data[1:].reshape(601, 40, 40, 4).transpose(1, 2, 3, 0)


@lru_cache(None)
def data():
    filename = os.environ.get("RAEDER_ZIP")
    if not filename:
        raise ValueError(
            "Set RAEDER_ZIP to the archive path described in validation/README.md"
        )
    table = read_sheet(Path(filename).read_bytes())
    if not np.all(table[:, :, ::2] == table[0, 0, 0]):
        raise ValueError("Different voltage grids")
    v = -15 * table[0, 0, 0, ::-1]
    if not (np.all(np.diff(v) > 0) and 0 < v[0] < 0.003 and 14.99 < v[-1] < 15):
        raise ValueError("Voltage grid changed")
    target = np.linspace(v[0], v[-1], 128)
    yf = (table[:, :, 1] - 51.32) * 1e-12
    spectra = np.array(
        [np.interp(target, v, row) for row in yf.reshape(1600, 601)]
    ).reshape(40, 40, 128)
    return spectra, target


@lru_cache(None)
def features():
    coords = np.indices((40, 40)).reshape(2, -1).T
    return (coords - coords.mean(axis=0)) / coords.std(axis=0), coords


def acquire(seed, old, rate=0.10):
    curves, v = data()
    base = old.TipReplay(
        old.ArrayTwin(np.zeros((40, 40)), curves, v), 51, 1.0, seed, jitter=0.05
    )
    stream = old.scope.AnyKindTwin(
        base, rate=rate, kinds=old.scope.NEW_KINDS, seed=seed
    )
    shared = old.SharedInput(stream)

    def prop(c):
        return float(np.log10(max(c[v >= 12].mean(), 1e-13)))

    run = old.run_checked(
        shared,
        prop,
        "spread",
        n_seed=10,
        budget=40,
        seed=seed,
        guard=old.DriftGuard(),
        make_features=lambda *_: features(),
    )
    for i, (line, (r, c, _)) in enumerate(zip(shared.lines, stream.log, strict=True)):
        if (
            list(map(int, line.split()[:3])) != [i + 1, r, c]
            or (r, c) != tuple(run.measured[i])
            or prop(old.decode(line)) != run.values[i]
        ):
            raise ValueError("Unmatched measurement")
    task = old.TASK.replace("0 to 1.25 V", "approximately 0.002 to 14.999 V")
    return run, stream.log, old.SYSTEM, task + "\n".join(shared.lines) + "\n"


if __name__ == "__main__":
    import urllib.request

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python experiments/raeder_cafm.py OUTPUT.zip")
    with urllib.request.urlopen(URL, timeout=120) as response:
        payload = verify(response.read(20_000_000))
    with Path(sys.argv[1]).open("xb") as output:
        output.write(payload)
