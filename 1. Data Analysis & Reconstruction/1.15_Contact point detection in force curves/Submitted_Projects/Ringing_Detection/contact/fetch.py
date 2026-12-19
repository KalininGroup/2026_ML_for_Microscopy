"""Fetch evenly spaced scan lines of raw WaveMode deflection from a remote .nhf file.

Usage: python -m contact.fetch <name> <n_lines>        a file listed below, read over HTTP
       python -m contact.fetch <path.nhf> <n_lines>    any WaveMode NMA file on disk

Saves data/<name>.npz (int16 curves, forward and backward) and data/<name>.json
(instrument settings). Re-running is cheap: blocks are cached.
"""
import json
import pathlib
import sys

import h5py
import numpy as np

from contact.remote import RangeFile

# name: (Google Drive file id, size in bytes), from the Nanosurf challenge 1.14/1.15 folder
FILES = {
    "sbs_ps": ("1rQx7DCrzeYPlg8H3cg1bsx8RlbVw_RVa", 90043114),
    "ps_ldpe_106": ("1EsLTOgLLhXNKQAW3liaAgEcaKrqRacXe", 686129530),
    "sbs_ps_b": ("1_l5WaNiJ_vpXBDr028c4kSYHIG_b6JVV", 54900974),
    "ps_ldpe_104": ("1O4zO8A9_tmIKf4cFqypHGINmy3uLZoq3", 686129530),
    "ps_ldpe_106b": ("1zNuEYa9s0dm-lQIBYSp38uF6swD0g1nH", 686129530),
    "ps_ldpe_106c": ("1VlrIcgrirLx_9NmnNdUCtAXhLLGxt2oT", 686129530),
    "ps_ldpe_95a": ("17nUdtnv0mjcpgoeVQKiOyC8l6bnvRIRo", 686129530),
    "ps_ldpe_95b": ("1yVFgJYIv6chEMLl8vmNuJ5e2eCYChk9n", 686129530),
    "ps_ldpe_96": ("16ZvVfoofc0G242_hB287tWyIGYNwnYHF", 686129530),
}


def main(name, n_lines):
    if name.endswith(".nhf"):
        rf, source, name = None, name, pathlib.Path(name).stem
    else:
        rf = source = RangeFile(*FILES[name])
    pathlib.Path("data").mkdir(exist_ok=True)
    with h5py.File(source, "r") as f:
        group = f["group_0000"]
        meta = {k: str(v) for k, v in group.attrs.items()}
        out = {}
        for sub, direction in (("subgroup_0000", "forward"), ("subgroup_0001", "backward")):
            scan = group[sub]
            nx, ny = (int(v) for v in scan.attrs["rect_axis_size"])
            curves = next(
                d for d in scan.values()
                if d.attrs.get("signal_name", "") == "Fast In Deflection (16bit)"
            )
            samples = curves.size // (nx * ny)
            lines = np.linspace(0, ny - 1, n_lines).astype(int)
            rows = []
            for n, line in enumerate(lines):
                lo = line * nx * samples
                rows.append(curves[lo : lo + nx * samples].reshape(nx, samples))
                print(direction, n + 1, "/", n_lines, "fetched", rf.fetched if rf else "local", flush=True)
                # save as we go so a dropped connection keeps what arrived
                out[direction] = np.stack(rows)
                np.savez(f"data/{name}.npz", lines=lines[: len(rows)], **out)
        meta.update(shape=[nx, ny], samples=samples)
    with open(f"data/{name}.json", "w") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
