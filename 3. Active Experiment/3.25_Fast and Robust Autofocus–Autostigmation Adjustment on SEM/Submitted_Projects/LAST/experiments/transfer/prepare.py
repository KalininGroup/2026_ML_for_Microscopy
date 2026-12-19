"""DeepFocus parts 0/1 (train_valid only; part 2 is never read) -> downsampled uint8 arrays.
Label of a pair (base, pert_k): base aberration (def, astx, asty) parsed from the file name; k = focus perturbation."""

import argparse
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

PAT = re.compile(
    r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_(base|pert(-?\d+))\.png$"
)


def load(job):
    zp, names = job
    z = zipfile.ZipFile(zp)
    out = []
    for n in names:
        im = (
            Image.open(io.BytesIO(z.read(n))).convert("L").resize((512, 384), Image.BOX)
        )
        out.append(np.asarray(im, np.uint8))
    return names, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part0")
    parser.add_argument("part1")
    parser.add_argument("output")
    args = parser.parse_args()
    recs, imgs = [], []
    for part, zp in enumerate((args.part0, args.part1)):
        z = zipfile.ZipFile(zp)
        names = [n for n in z.namelist() if PAT.search(n)]
        chunks = [(zp, names[i : i + 40]) for i in range(0, len(names), 40)]
        with ProcessPoolExecutor(4) as pool:
            for ns, ims in pool.map(load, chunks):
                for n, im in zip(ns, ims):
                    m = PAT.search(n)
                    recs.append(
                        (
                            part,
                            int(m[1]),
                            int(m[2]),
                            int(m[3]),
                            int(m[4]),
                            0 if m[5] == "base" else int(m[6]),
                        )
                    )
                    imgs.append(im)
        print("part", part, len(names), flush=True)
    with open(args.output, "xb") as output:
        np.savez(output, meta=np.array(recs, np.int64), imgs=np.stack(imgs))
    print("done", len(recs))
