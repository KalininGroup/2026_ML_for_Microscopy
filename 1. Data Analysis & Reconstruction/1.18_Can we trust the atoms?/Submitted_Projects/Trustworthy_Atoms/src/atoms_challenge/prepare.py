"""Convert pinned public sources without running arbitrary pickle constructors."""

import hashlib
import warnings
from pathlib import Path

import numpy as np

from .data import save_dataset, split_for_group, to_xy
from .download import verify
from .restricted_pickle import load, load_names
from .sources import SOURCES


# Identifies our audited download, not an author-confirmed reference checksum.
WEI_AUDITED_SHA256 = "1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f"
WEI_BAD_RAW_KEYS = frozenset(f"{i:04d}" for i in range(145, 155))


def particlelocseg(path, out, kind="experimental", max_scenes=None, allow_large=False):
    if kind != "experimental" and not allow_large:
        raise ValueError(
            "Large-source preparation requires --allow-large; unpickling needs several GB RAM"
        )
    verify(path, SOURCES[kind])
    with Path(path).open("rb") as fh:
        data = load(fh, allow_pandas=kind != "experimental")
    limit = (
        len(data["images"])
        if max_scenes is None
        else min(max_scenes, len(data["images"]))
    )
    if limit <= 0:
        raise ValueError("max_scenes must be positive")

    def samples():
        for i in range(limit):
            group = f"particlelocseg-{kind}-{i:05d}"
            if kind == "experimental":
                images = [("original", data["images"][i])]
                xy = to_xy(data["points"][i], np.asarray(images[0][1]).shape, "row-col")
                split, domain = "test", "experimental"
            else:
                base = np.asarray(data["images"][i])
                frame = data["dataframes"][i]
                xy = to_xy(
                    np.column_stack([frame["x"], frame["y"]]), base.shape, "fraction-xy"
                )
                images = (
                    [
                        (f"noise-{j:02d}", image)
                        for j, image in enumerate(data["benchmark_sets"][i])
                    ]
                    if kind == "ladder"
                    else [("original", base)]
                )
                split, domain = (
                    ("train" if kind == "training" else split_for_group(group)),
                    "procedural-synthetic",
                )
            for level, image in images:
                yield dict(
                    image_id=f"{group}-{level}",
                    image=image,
                    xy=xy,
                    group_id=group,
                    split=split,
                    domain=domain,
                    noise_level=level,
                    pixel_size_nm="",
                    source="doi:10.5281/zenodo.10887716",
                )

    return save_dataset(
        samples(),
        out,
        {
            "dataset": "ParticleLocSeg",
            "kind": kind,
            "source": "https://doi.org/10.5281/zenodo.10887716",
            "license": "CC-BY-4.0",
            "coordinate_order": "xy = column,row",
            "coordinate_unit": "pixel",
            "source_md5": SOURCES[kind]["md5"],
            "experimental_labels": "approximate references",
            "split_note": "All experimental images test-only. Synthetic variants share base-scene split. Original synthetic test set partitioned into development validation and test; not an official source split.",
        },
    )


def wei(path, out, expected_sha256):
    import h5py

    checksum = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            checksum.update(block)
    source_sha256 = checksum.hexdigest()
    if source_sha256 != expected_sha256.lower():
        raise ValueError(
            "Wei local SHA256 does not match the recorded download checksum"
        )

    audited_snapshot = source_sha256 == WEI_AUDITED_SHA256
    if not audited_snapshot:
        warnings.warn(
            "Wei file differs from the audited snapshot. The recorded checksum "
            "verifies your local copy, not its scientific correctness. Check provenance "
            "and coordinate overlays; the known raw-duplicate check still applies. "
            "See data/README.md#wei-integrity-notice.",
            UserWarning,
            stacklevel=2,
        )
    exclusions, records = [], {}

    def samples():
        with h5py.File(path, "r") as f:
            raw_0144 = f["raw/0144"][()] if "raw/0144" in f else None
            table = f["metadata/table"]
            numbers = load_names(table.attrs["values_block_0_kind"])
            strings = load_names(table.attrs["values_block_1_kind"])
            for row in table:
                meta = dict(
                    zip(numbers, map(float, row["values_block_0"]), strict=True)
                )
                meta.update(
                    zip(
                        strings,
                        [x.decode().rstrip("\x00") for x in row["values_block_1"]],
                        strict=True,
                    )
                )
                if not meta["Type"].lower().startswith("exp"):
                    continue  # experimental transfer only
                key = meta["key"]
                image = np.asarray(
                    f["raw"][key]
                )  # do not silently substitute processed /imgs
                if key in WEI_BAD_RAW_KEYS and (
                    audited_snapshot
                    or (raw_0144 is not None and np.array_equal(image, raw_0144))
                ):
                    exclusions.append(
                        {
                            "key": key,
                            "reason": "/raw repeats /raw/0144 and is mismatched to this record's labels/calibration",
                        }
                    )
                    continue
                if image.shape != f["imgs"][key].shape:
                    raise ValueError(
                        "Wei /raw and /imgs shapes differ; verify coordinate registration before import"
                    )
                xy = to_xy(f["coords"][key][()], image.shape, "xy")
                # Repeated labels flag dependent variants. Ignore annotation order;
                # different label sets are not proof of independent acquisitions.
                ordered_xy = xy[np.lexsort((xy[:, 1], xy[:, 0]))].astype("<f8")
                ordered_xy[ordered_xy == 0] = 0  # canonicalize signed zero
                label_hash = hashlib.sha256(ordered_xy.tobytes()).hexdigest()
                pixel_pm = next(
                    (v for k, v in meta.items() if k.lower().startswith("pixelsize")),
                    None,
                )
                pixel_nm = (
                    pixel_pm / 1000
                    if pixel_pm is not None and np.isfinite(pixel_pm) and pixel_pm > 0
                    else ""
                )
                material = next(
                    (value.strip() for field, value in meta.items()
                     if field.lower() in {"material", "material_orientation"}
                     and isinstance(value, str) and value.strip()),
                    "unreported",
                )
                records[f"wei-{key}"] = {"material": material}
                yield dict(
                    image_id=f"wei-{key}",
                    image=image,
                    xy=xy,
                    group_id=f"wei-labels-{label_hash}",
                    split="test",
                    domain="experimental",
                    noise_level="original",
                    pixel_size_nm=pixel_nm,
                    source="doi:10.18126/E73H-3W6N",
                )

    result = save_dataset(
        samples(),
        out,
        {
            "dataset": "Wei atom benchmark",
            "source": "https://doi.org/10.18126/E73H-3W6N",
            "license": "CC-BY-4.0",
            "source_sha256": source_sha256,
            "source_bytes": Path(path).stat().st_size,
            "matches_audited_snapshot": audited_snapshot,
            "checksum_note": "Identifies the local download; not an author-confirmed reference checksum.",
            "image_key": "/raw",
            "records": records,
            "excluded_records": exclusions,
            "coordinate_order": "xy = column,row",
            "coordinate_unit": "pixel",
            "split_note": "Experimental-only evaluation; no training/development selection allowed.",
            "grouping_note": "Identical coordinate sets share a group_id. Resample these groups together; merge further known dependencies. Distinct groups do not establish independent acquisitions.",
        },
    )
    if exclusions:
        warnings.warn(
            f"Excluded {len(exclusions)} mismatched Wei /raw records: "
            + ", ".join(item["key"] for item in exclusions)
            + ". No /imgs substitution was made. Details are in metadata.json; "
            "see data/README.md#wei-integrity-notice.",
            UserWarning,
            stacklevel=2,
        )
    return result


def demo(out):
    """Tiny deterministic procedural fixture; not a dataset and not scientific evidence."""
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:64, :64]
    samples = []
    for scene in range(6):
        xy = np.array(
            [(x, y) for y in range(10, 58, 10) for x in range(10, 58, 10)], dtype=float
        )
        xy += rng.uniform(-1, 1, xy.shape)
        clean = sum(
            np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2**2)) for x, y in xy
        )
        group = f"demo-scene-{scene:02d}"
        for level, noise in enumerate([0.08, 0.25, 0.5]):
            samples.append(
                dict(
                    image_id=f"{group}-noise-{level}",
                    image=clean + rng.normal(0, noise, clean.shape),
                    xy=xy,
                    group_id=group,
                    split="validation" if scene < 2 else "test",
                    domain="demo-only",
                    noise_level=str(level),
                    pixel_size_nm="",
                    source="repository-demo-generator",
                )
            )
    return save_dataset(
        samples,
        out,
        {
            "dataset": "NON-SCIENTIFIC DEMO FIXTURE",
            "license": "MIT",
            "purpose": "Software smoke test only; not ParticleLocSeg and not evidence of microscopy performance.",
        },
    )
