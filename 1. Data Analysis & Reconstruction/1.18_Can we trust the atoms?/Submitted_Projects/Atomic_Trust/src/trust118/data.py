"""Dataset access: manifests with development sub-splits, images, clean bases for training.

Prepared datasets follow the starter format (`manifest.csv` + `images/<id>.npz`). The official
"validation" split of the noise ladder is our development data; it is divided by base scene into
"dev-train" (network training) and "dev-calib" (tuning, selection, confidence fitting). The
official "test" split is the evaluation set ("eval"); experimental datasets are "eval" only.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def dev_subsplit(group_id: str) -> str:
    """Deterministic, scene-level assignment of a development scene to dev-train or dev-calib."""
    h = int(hashlib.sha256(f"trust118:{group_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev-train" if h < config.DEV_TRAIN_FRACTION else "dev-calib"


def manifest(ds_dir, subsplit=None) -> pd.DataFrame:
    """Read a starter manifest; add `level` (noise level, NaN if none) and `subsplit`."""
    from atoms_challenge.data import read_manifest
    df = pd.DataFrame(read_manifest(ds_dir))
    df["level"] = pd.to_numeric(df["noise_level"].str.extract(r"(\d+)$")[0], errors="coerce")
    df["subsplit"] = [dev_subsplit(g) if s == "validation" else "eval"
                      for g, s in zip(df.group_id, df.split)]
    if config.MAX_SCENES:  # smoke mode: first N groups of every subsplit
        first = (df.drop_duplicates("group_id").sort_values("group_id")
                 .groupby("subsplit").head(config.MAX_SCENES).group_id)
        df = df[df.group_id.isin(set(first))]
    if subsplit is not None:
        keep = [subsplit] if isinstance(subsplit, str) else list(subsplit)
        df = df[df.subsplit.isin(keep)]
    return df.reset_index(drop=True)


def read_image(ds_dir, row):
    """Return (image, reference xy) for one manifest row (dict, Series or itertuples row)."""
    file = row["file"] if isinstance(row, dict) else row.file
    with np.load(Path(ds_dir) / file, allow_pickle=False) as d:
        return np.asarray(d["image"], float), np.asarray(d["xy"], float)


WEI_URL = ("https://data.materialsdatafacility.org/foundry/"
           "foundry_wei_atom_locating_benchmark_v1.1/wei_atom.h5")
PLSEG_URL = ("https://zenodo.org/api/records/10887716/files/"
             "weights_localization_model.pth/content")


def download(url, dest, algo, expected, retries=20):
    """Resumable HTTPS download, published atomically only after the checksum matches."""
    import urllib.request
    dest = Path(dest)
    if dest.exists():
        if _digest(dest, algo) == expected:
            return dest
        raise ValueError(f"{dest} exists but its {algo} does not match; remove it and retry")
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(retries):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "trust118/2.0",
                                                   **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have else "wb") as fh:
                if have and r.status != 206:  # server ignored the range: restart
                    fh.truncate(0)
                while block := r.read(1 << 20):
                    fh.write(block)
            break
        except OSError:
            continue
    if _digest(part, algo) != expected:
        raise ValueError(f"{algo} mismatch for {url}; download corrupted or source changed")
    part.replace(dest)
    return dest


def _digest(path, algo):
    h = hashlib.new(algo)
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_clean_bases(source_pickle, ladder_dir, out_file):
    """Save the noise-free base image of every dev-train scene (supervised denoiser target).

    The ladder pickle stores, for each base scene i, the clean image `images[i]` next to its
    twelve noisy variants `benchmark_sets[i]`. Only dev-train scenes are kept, so no evaluation
    or dev-calib scene contributes to network training."""
    out_file = Path(out_file)
    if out_file.exists():
        return out_file
    from atoms_challenge.download import verify
    from atoms_challenge.restricted_pickle import load
    from atoms_challenge.sources import SOURCES
    verify(source_pickle, SOURCES["ladder"])
    df = manifest(ladder_dir, "dev-train")
    wanted = sorted(df.group_id.unique())
    with Path(source_pickle).open("rb") as fh:
        data = load(fh, allow_pandas=True)
    groups, cleans = [], []
    for g in wanted:
        i = int(g.rsplit("-", 1)[1])
        groups.append(g)
        cleans.append(np.asarray(data["images"][i], np.float32))
    del data
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_file, group_id=np.array(groups), clean=np.stack(cleans))
    return out_file
