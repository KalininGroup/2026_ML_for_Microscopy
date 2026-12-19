"""Inspect nominal Park v2 fields without applying physical calibration.

Field layout reference https://raw.githubusercontent.com/cbuehler/gwyddion/master/modules/file/psia.c
The two correlations use unscaled float samples, before applying signed gain.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tf


def inspect_file(p):
    with tf.TiffFile(p) as t:
        g = t.pages[0]
        tags = g.tags
        h = tags[50435].value

        def read(fmt, off):
            return struct.unpack_from("<" + fmt, h, off)

        def string(off, n=16):
            return h[off : off + n].decode("utf-16le").split(chr(0))[0]

        if (
            tags[50432].value != 0x0E031301
            or tags[50433].value != 0x01000002
            or len(h) < 352
            or read("I", 348)[0] != 2
        ):
            raise ValueError(f"Unsupported Park header or data type in {p}")
        nx, ny = read("II", 100)
        sx, sy, ox, oy = read("dddd", 140)
        gain, scale, offset = read("ddd", 220)
        if (ny, nx) != g.shape or read("I", 136)[0]:
            raise ValueError("Only unswapped matching grids supported")
        data = np.frombuffer(tags[50434].value, "<f4").reshape(ny, nx)
        a = g.asarray()
        return dict(
            material=p.parents[2].name,
            position=p.parents[1].name,
            file=p.name,
            channel=string(4, 64),
            magic=hex(tags[50432].value),
            version=hex(tags[50433].value),
            time=tags[306].value,
            nx=nx,
            ny=ny,
            x_um=sx,
            y_um=sy,
            offx=ox,
            offy=oy,
            angle=read("d", 108)[0],
            swap=read("I", 136)[0],
            setpoint_unit=string(188),
            gain=gain,
            scale=scale,
            offset=offset,
            unit=string(244),
            r_flip=np.corrcoef(data[::-1].ravel(), a.ravel())[0, 1],
            r_same=np.corrcoef(data.ravel(), a.ravel())[0, 1],
            min=data.min(),
            max=data.max(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    files = sorted(args.data.glob("*/Position */SDM/*.tiff"))
    if not files:
        raise FileNotFoundError(
            "No matching TIFFs under the supplied Hackathon directory"
        )
    pd.DataFrame([inspect_file(p) for p in files]).to_csv(
        args.destination, index=False, mode="x"
    )
