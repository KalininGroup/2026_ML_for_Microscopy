"""Publish and verify immutable offline datasets from the local challenge archives."""

import errno
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage

from .api import DATASETS, MASKS, Case
from .masks import proposals
from .metrics import SSIM_WINDOW, ssim_reference_support
from .organizer_io import load_data

GENERATOR_VERSION = 3
FOLDS = 5
REPLICATES = 5
ROLES = ("train", "calibration", "validation")
NEIGHBORS = np.ones((3, 3), dtype=bool)
DEFAULT_GROUP_MAPPING = Path(__file__).resolve().parents[1] / "configs/groups.json"


@dataclass
class _Image:
    dataset: str
    image_id: str
    group_id: str
    original_kind: str
    truth: np.ndarray
    original_mask: np.ndarray


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _array_hash(array):
    canonical = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    digest = hashlib.sha256(f"{canonical.dtype.str}:{canonical.shape}:".encode())
    digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def _seed(*parts):
    encoded = json.dumps(parts, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def _sources(source):
    paths = [
        source / f"{dataset}{suffix}"
        for dataset in DATASETS
        for suffix in (".npz", "_manifest.json")
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required local challenge files are missing: " + ", ".join(missing)
        )
    return {path.name: _file_hash(path) for path in paths}


def _read_mapping(path):
    if path is None:
        return None
    content = Path(path).read_bytes()
    data = json.loads(content)
    if not isinstance(data, dict) or data.keys() - {
        "groups",
        "folds",
        "version",
        "collection",
    }:
        raise ValueError(
            f"{path}: expected a JSON object with groups and optional folds"
        )
    groups, folds = data.get("groups", {}), data.get("folds", {})
    if "version" in data and (type(data["version"]) is not int or data["version"] < 1):
        raise ValueError(f"{path}: version must be a positive integer")
    if not isinstance(groups, dict) or any(
        not isinstance(group, str) or not group.strip() for group in groups.values()
    ):
        raise ValueError(f"{path}: groups must map image IDs to nonempty group names")
    if not isinstance(folds, dict) or any(
        type(fold) is not int or fold not in range(FOLDS) for fold in folds.values()
    ):
        raise ValueError(
            f"{path}: folds must map group names to integers 0 through {FOLDS - 1}"
        )
    result = {
        "groups": groups,
        "folds": folds,
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    for key in ("version", "collection"):
        if key in data:
            result[key] = data[key]
    return result


def _images(source):
    for dataset in DATASETS:
        data, manifest = load_data(dataset, data_dir=source)
        if not data or data.keys() != manifest.keys():
            raise ValueError(f"{dataset}: image archive and manifest IDs do not match")
        for image_id, arrays in sorted(data.items()):
            entry = manifest[image_id]
            truth = arrays.get("masked")
            original = arrays.get("mask")
            if (
                truth is None
                or original is None
                or truth.ndim != 2
                or not truth.size
                or original.shape != truth.shape
                or original.dtype != np.bool_
                or truth.dtype.kind != "f"
                or not np.array_equal(np.isnan(truth), original)
                or not np.isfinite(truth[~original]).all()
                or entry.get("dataset", dataset) != dataset
                or entry.get("mask_kind") not in MASKS
                or tuple(entry.get("shape", truth.shape)) != truth.shape
            ):
                raise ValueError(
                    f"{dataset}/{image_id}: invalid masked image or manifest metadata"
                )
            # Fully observed examples are reserved for a separate, independent benchmark.
            if not original.any():
                continue
            prefix, sep, suffix = image_id.rpartition("_")
            if (
                dataset in ("afm_height", "pfm_amplitude")
                and prefix == dataset
                and sep
                and suffix.isdecimal()
            ):
                group = f"afm_pfm/{int(suffix)}"
            else:
                group = f"{dataset}/{image_id}"
            truth.setflags(write=False)
            yield _Image(dataset, image_id, group, entry["mask_kind"], truth, original)


def _group_images(images, mapping):
    """Rename or merge whole groups; contradictory names must never split a pair."""
    if mapping is None:
        return images
    explicit = mapping["groups"]
    image_ids = {image.image_id for image in images}
    if len(image_ids) != len(images):
        raise ValueError("Group mapping requires globally unique image IDs")
    unknown_images = explicit.keys() - image_ids
    if unknown_images:
        raise ValueError(
            "Group mapping has unknown image IDs: " + ", ".join(sorted(unknown_images))
        )
    overrides = defaultdict(set)
    for image in images:
        if image.image_id in explicit:
            overrides[image.group_id].add(explicit[image.image_id])
    for group, names in overrides.items():
        if len(names) > 1:
            raise ValueError(
                f"Group mapping would split known group {group!r}: "
                + ", ".join(sorted(names))
            )
    for image in images:
        names = overrides[image.group_id]
        if image.image_id in explicit:
            image.group_id = explicit[image.image_id]
        elif len(names) == 1:
            image.group_id = next(iter(names))
    unknown_groups = mapping["folds"].keys() - {image.group_id for image in images}
    if unknown_groups:
        raise ValueError(
            "Group mapping has folds for unknown groups: "
            + ", ".join(sorted(unknown_groups))
        )
    return images


def _resolve_mapping(images, override):
    """Activate verified Challenge pairs by collection identity, independent of NPZ packing."""
    defaults = _read_mapping(DEFAULT_GROUP_MAPPING)
    collection = defaults["collection"]
    expected = {
        dataset: {f"{dataset}_{index:04d}" for index in range(spec["image_count"])}
        for dataset, spec in collection.items()
    }
    complete = all(
        {image.image_id for image in images if image.dataset == dataset} == ids
        for dataset, ids in expected.items()
    ) and all(
        list(image.truth.shape) == collection[image.dataset]["shape"]
        for image in images
    )
    if not complete:
        if any(
            image.image_id in expected[image.dataset]
            and list(image.truth.shape) == collection[image.dataset]["shape"]
            for image in images
        ):
            raise ValueError(
                "Incomplete Challenge collection: expected complete dataset ID sets "
                "and 256x256 images before applying verified groups. Restore all local "
                "source images; confirmed pairs must not be separated."
            )
        return override

    _group_images(images, defaults)
    _group_images(images, override)
    effective = {
        "version": defaults["version"],
        "groups": {image.image_id: image.group_id for image in images},
        "folds": override["folds"] if override else defaults["folds"],
        "default_sha256": defaults["sha256"],
        "override_sha256": override["sha256"] if override else None,
    }
    effective["sha256"] = hashlib.sha256(
        json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return effective


def _known_windows(original):
    return ssim_reference_support(~original)


def _assign_folds(images, seed, pinned_folds):
    groups = defaultdict(list)
    for image in images:
        groups[image.group_id].append(image)
    buckets = defaultdict(list)
    for group_id, items in groups.items():
        channel_signature = tuple(sorted(image.dataset for image in items))
        minimum_windows = min(
            np.count_nonzero(_known_windows(image.original_mask)) for image in items
        )
        buckets[channel_signature].append((group_id, minimum_windows))
    folds = dict(pinned_folds)
    fold_images = [Counter() for _ in range(FOLDS)]
    for group_id, fold in pinned_folds.items():
        fold_images[fold].update(image.dataset for image in groups[group_id])
    for channels, members in sorted(buckets.items()):
        # Balance each channel signature while spreading clean SSIM support across folds.
        ordered = sorted(
            members, key=lambda member: (-member[1], _seed(seed, "split", member[0]))
        )
        offset = _seed(seed, "fold_offset", channels) % FOLDS
        for group, _ in ordered:
            if group in folds:
                continue
            fold = min(
                range(FOLDS),
                key=lambda index: (
                    sum(fold_images[index][channel] > 0 for channel in set(channels)),
                    sum(fold_images[index][channel] for channel in channels),
                    (index - offset) % FOLDS,
                ),
            )
            folds[group] = fold
            fold_images[fold].update(channels)
    return folds


def _choose_mask(kind, image, rng, replicate, seen, windows, border):
    visible = ~image.original_mask
    visible_count = np.count_nonzero(visible)
    if visible_count < 2:
        return None, "insufficient_visible_pixels"
    has_windows = windows.any()
    best = None
    reason = "no_nonempty_holdout_with_visible_context"
    for geometry, details in proposals(kind, visible, rng, replicate):
        holdout = geometry & visible
        count = int(np.count_nonzero(holdout))
        if not 0 < count < visible_count:
            continue
        checksum = _array_hash(holdout)
        if checksum in seen:
            reason = "duplicate_holdout"
            continue

        overlap = int(np.count_nonzero(geometry & image.original_mask))
        contact = int(np.count_nonzero(holdout & border))
        centers = int(np.count_nonzero(holdout & windows))
        if kind in ("cutoff", "scan_lines", "dropped_pixels"):
            rank = (0,)
        else:
            rank = (
                has_windows and not centers,
                overlap / (count + overlap),
                contact / count,
            )
        if best is None or rank < best[0]:
            best = (rank, holdout, checksum, details, count, overlap, contact, centers)
        if not any(rank):
            break

    if best is None:
        return None, reason
    _, holdout, checksum, details, count, overlap, contact, centers = best
    seen.add(checksum)
    return (holdout, checksum, details, count, overlap, contact, centers), None


def _input_hash(truth, holdout):
    masked = truth.copy()
    masked[holdout] = np.nan
    return _array_hash(masked)


def _image_cases(image, seed, windows):
    original = image.original_mask
    border = ndimage.binary_dilation(original, structure=NEIGHBORS) & ~original
    visible_count = int(np.count_nonzero(~original))
    rows, packed_masks, skipped = [], [], []
    for kind in MASKS:
        seen = set()
        for replicate in range(REPLICATES):
            case_id = f"{image.dataset}/{image.image_id}/{kind}/{replicate}"
            case_seed = _seed(seed, image.dataset, image.image_id, kind, replicate)
            row = {
                "case_id": case_id,
                "mask_kind": kind,
                "replicate": replicate,
                "seed": case_seed,
            }
            result, reason = _choose_mask(
                kind,
                image,
                np.random.default_rng(case_seed),
                replicate,
                seen,
                windows,
                border,
            )
            if result is None:
                skipped.append({**row, "reason": reason})
                continue
            holdout, checksum, geometry, count, overlap, contact, centers = result
            rows.append(
                {
                    **row,
                    "geometry": geometry,
                    "holdout_pixels": count,
                    "geometric_pixels": count + overlap,
                    "overlap_pixels": overlap,
                    "contact_pixels": contact,
                    "remaining_visible_pixels": visible_count - count,
                    "ssim_centers": centers,
                    "holdout_sha256": checksum,
                    "input_sha256": _input_hash(image.truth, holdout),
                    "input_mask_sha256": _array_hash(original | holdout),
                }
            )
            packed_masks.append(np.packbits(holdout, bitorder="little"))
    width = (original.size + 7) // 8
    return (
        rows,
        np.asarray(packed_masks, dtype=np.uint8).reshape(len(packed_masks), width),
        skipped,
    )


def _role(image_fold, rotation):
    if image_fold == rotation:
        return "validation"
    if image_fold == (rotation + 1) % FOLDS:
        return "calibration"
    return "train"


def _rotations(images):
    rotations = []
    for rotation in range(FOLDS):
        by_role = {}
        for role in ROLES:
            members = [
                image for image in images if _role(image["fold"], rotation) == role
            ]
            by_role[role] = {
                "folds": [
                    fold for fold in range(FOLDS) if _role(fold, rotation) == role
                ],
                "group_ids": sorted({image["group_id"] for image in members}),
                "images": {
                    dataset: sum(image["dataset"] == dataset for image in members)
                    for dataset in DATASETS
                },
                "cases": {
                    dataset: dict(
                        Counter(
                            row["mask_kind"]
                            for image in members
                            if image["dataset"] == dataset
                            for row in image["cases"]
                        )
                    )
                    for dataset in DATASETS
                },
            }
        rotations.append(by_role)
    return rotations


def _limitations(images, rotations):
    limitations = [
        (
            "Philipp reports that the 19 STEM tiles were taken from two frames (15 + 4). "
            "The challenge metadata do not identify the source frame of each tile. "
            "Without verified groups, STEM evaluation is exploratory."
        ),
        (
            "AFM height and PFM amplitude with matching numeric IDs share a group by default. "
            "The verified Challenge collection additionally keeps the confirmed KPFM pairs "
            "and AFM/PFM pairs together using configs/groups.json. "
            "Further dependencies across AFM/PFM images are unknown and image-level results "
            "cannot establish independence across specimens, sessions or sequences."
        ),
    ]
    for dataset in DATASETS:
        groups = {image["group_id"] for image in images if image["dataset"] == dataset}
        present_folds = {
            image["fold"] for image in images if image["dataset"] == dataset
        }
        if len(present_folds) < FOLDS:
            limitations.append(
                f"{dataset}: {len(groups)} groups span {len(present_folds)} of {FOLDS} folds."
            )
        for index, rotation in enumerate(rotations, start=1):
            missing = [
                role
                for role in ROLES
                if not any(rotation[role]["cases"][dataset].values())
            ]
            if missing:
                limitations.append(
                    f"{dataset}: rotation {index} has no cases for {', '.join(missing)}."
                )
    return limitations


def _build(source, directory, seed, fingerprints, mapping):
    images = _group_images(list(_images(source)), mapping)
    folds = _assign_folds(images, seed, mapping["folds"] if mapping else {})
    records, masks = [], {}
    for index, image in enumerate(images):
        archive_key = f"image_{index:04d}"
        windows = _known_windows(image.original_mask)
        cases, encoded, skipped = _image_cases(image, seed, windows)
        masks[archive_key] = encoded
        records.append(
            {
                "dataset": image.dataset,
                "image_id": image.image_id,
                "group_id": image.group_id,
                "original_mask_kind": image.original_kind,
                "fold": folds[image.group_id],
                "archive_key": archive_key,
                "shape": list(image.truth.shape),
                "truth_sha256": _array_hash(image.truth),
                "original_mask_sha256": _array_hash(image.original_mask),
                "cases": cases,
                "skipped": skipped,
            }
        )
    rotations = _rotations(records)
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "sources": fingerprints,
        "group_mapping": mapping,
        "grouping_assumption": (
            "AFM height and PFM amplitude with matching numeric IDs share a group. "
            "For the verified Challenge collection, configs/groups.json additionally "
            "groups confirmed similar pairs. Overrides rename or merge whole groups. "
            "STEM source-frame membership remains unknown."
        ),
        "limitations": _limitations(records, rotations),
        "reference_benchmark": "Reserved for complete numerical examples outside this dataset.",
        "ssim_window": SSIM_WINDOW,
        "images": records,
        "rotations": rotations,
    }
    directory.mkdir()
    np.savez_compressed(directory / "masks.npz", **masks)
    content = (
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    (directory / "manifest.json").write_bytes(content)
    (directory / "manifest.sha256").write_text(digest + "\n", encoding="ascii")
    return digest


def _manifest(directory):
    path = directory / "manifest.json"
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != (directory / "manifest.sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"{path}: manifest checksum mismatch")
    manifest = json.loads(content)
    if manifest.get("generator_version") != GENERATOR_VERSION:
        raise ValueError(
            f"{path}: dataset generator version {manifest.get('generator_version')} "
            f"is incompatible with version {GENERATOR_VERSION} (verified groups and "
            "server-default 7x7 SSIM support). Prepare a new --root and rerun methods; "
            "old manifests, predictions and reports must not be mixed with this dataset."
        )
    return digest, manifest


def _reuse(source, directory, seed, mapping):
    _, manifest = _manifest(directory)
    if manifest["seed"] != seed:
        raise ValueError(
            f"{directory}: dataset already exists with seed {manifest['seed']}"
        )
    if manifest["group_mapping"] != mapping:
        raise ValueError(
            f"{directory}: dataset already exists with a different group mapping"
        )
    return load(source, directory)[0]


def prepare(
    source: Path, directory: Path, seed: int, mapping: Path | None = None
) -> str:
    """Create the dataset once or verify and reuse an existing matching dataset."""
    source, directory = Path(source), Path(directory)
    fingerprints = _sources(source)
    group_mapping = _resolve_mapping(list(_images(source)), _read_mapping(mapping))
    if directory.exists() and any(directory.iterdir()):
        return _reuse(source, directory, seed, group_mapping)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trustfill-data-", dir=directory.parent) as temp:
        staging = Path(temp) / "dataset"
        digest = _build(source, staging, seed, fingerprints, group_mapping)
        try:
            staging.rename(directory)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return _reuse(source, directory, seed, group_mapping)
    return digest


def _load_cases(records, images, archive):
    if len(images) != len(records) or set(archive.files) != {
        row["archive_key"] for row in records
    }:
        raise ValueError(
            "Offline dataset images or mask archive do not match the manifest"
        )
    cases = []
    for image, record in zip(images, records, strict=True):
        if (
            image.dataset != record["dataset"]
            or image.image_id != record["image_id"]
            or image.group_id != record["group_id"]
            or image.original_kind != record["original_mask_kind"]
            or list(image.truth.shape) != record["shape"]
            or _array_hash(image.truth) != record["truth_sha256"]
            or _array_hash(image.original_mask) != record["original_mask_sha256"]
        ):
            raise ValueError(
                f"{image.dataset}/{image.image_id}: source image does not match the manifest"
            )
        packed = archive[record["archive_key"]]
        shape = (len(record["cases"]), (image.truth.size + 7) // 8)
        if packed.shape != shape or packed.dtype != np.uint8:
            raise ValueError(
                f"{image.dataset}/{image.image_id}: invalid packed mask shape or dtype"
            )
        for row, bits in zip(record["cases"], packed, strict=True):
            raw = np.unpackbits(bits, count=image.truth.size, bitorder="little")
            holdout = raw.astype(bool).reshape(image.truth.shape)
            mask = holdout | image.original_mask
            if (
                not holdout.any()
                or mask.all()
                or np.any(holdout & image.original_mask)
                or _array_hash(holdout) != row["holdout_sha256"]
                or _input_hash(image.truth, holdout) != row["input_sha256"]
                or _array_hash(mask) != row["input_mask_sha256"]
            ):
                raise ValueError(
                    f"{row['case_id']}: invalid holdout or input checksum mismatch"
                )
            holdout.setflags(write=False)
            cases.append(
                Case(
                    row["case_id"],
                    image.dataset,
                    image.image_id,
                    image.group_id,
                    record["fold"],
                    row["mask_kind"],
                    row["replicate"],
                    row["seed"],
                    image.truth,
                    holdout,
                )
            )
    return cases


def load(source: Path, directory: Path) -> tuple[str, list[Case]]:
    """Read the frozen masks, verifying the manifest, originals and derived inputs."""
    source, directory = Path(source), Path(directory)
    digest, manifest = _manifest(directory)
    if _sources(source) != manifest["sources"]:
        raise ValueError(
            f"{source}: source file checksums differ from the offline dataset manifest"
        )
    images = _group_images(list(_images(source)), manifest["group_mapping"])
    with np.load(directory / "masks.npz", allow_pickle=False) as archive:
        cases = _load_cases(manifest["images"], images, archive)
    return digest, cases


def select(cases: list[Case], mode: str, fold: int, role: str) -> list[Case]:
    """Select one of the mutually exclusive roles for a zero-based rotation."""
    if (
        mode not in ("quick", "standard", "full")
        or fold not in range(FOLDS)
        or role not in ROLES
    ):
        raise ValueError(
            f"Unknown mode, rotation or role: {mode!r}, {fold!r}, {role!r}"
        )
    selected = [case for case in cases if _role(case.fold, fold) == role]
    if mode != "quick":
        return selected
    selected = [case for case in selected if case.replicate == 0]
    if role == "train":
        return selected

    channels = defaultdict(lambda: defaultdict(list))
    for case in selected:
        channels[case.dataset][case.image_id].append(case)
    quick = []
    for dataset in DATASETS:
        # Two calibration images exercise spatial calibration without changing
        # the thirty validation cases. Prefer complete, SSIM-supported cases.
        candidates = []
        for _, image_cases in sorted(channels[dataset].items()):
            windows = _known_windows(np.isnan(image_cases[0].truth))
            rank = (
                len(image_cases),
                sum(np.any(c.holdout & windows) for c in image_cases),
            )
            candidates.append((rank, image_cases))
        count = 2 if role == "calibration" else 1
        for _, subset in sorted(candidates, key=lambda pair: pair[0], reverse=True)[
            :count
        ]:
            quick.extend(subset)
    return quick
