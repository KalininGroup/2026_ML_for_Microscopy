"""Evaluate frozen readouts against a separately transcribed visual reference."""

import argparse
from hashlib import md5, sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter

from .mos2_recall import run
from .smbfo_rescue import interior


def visual_views(archive_path, annotations):
    if md5(Path(archive_path).read_bytes()).hexdigest() != annotations["archive_md5"]:
        raise ValueError("Unexpected MoS2 source archive.")
    prefix = "atomic defect recognition code/monolayer/"
    with ZipFile(archive_path) as archive:
        image = np.asarray(Image.open(io.BytesIO(archive.read(prefix + "example.tif"))))
        mask = np.asarray(Image.open(io.BytesIO(archive.read(prefix + "real_mask_cut.png"))))
    for crop in annotations["crops"]:
        x, y = crop["center_xy"]
        size = crop["size"]
        left, top = x - size // 2, y - size // 2
        roi = np.s_[top:top + size, left:left + size]
        if image[roi].shape != (size, size) or not np.all(mask[roi] == 255):
            raise ValueError("Crop falls outside the author's clear region.")
        yield f"{x}-{y}", image[roi], interior(crop["xy"], (size, size)), annotations["pixel_nm"]


def figure_views(path, annotations):
    if sha256(Path(path).read_bytes()).hexdigest() != annotations["figure_sha256"]:
        raise ValueError("Unexpected STEM image checksum.")
    with Image.open(path) as figure:
        image = np.asarray(figure.convert("RGB"), dtype=float)
    scale = annotations["scoring_pixel_nm"]
    ratio = scale / annotations["source_pixel_nm"]
    for crop in annotations["crops"]:
        x, y = crop["origin_xy"]
        height, width = crop["shape"]
        pixels = image[y:y + height, x:x + width]
        if pixels.shape[:2] != (height, width) or np.any(np.ptp(pixels, axis=2) > 30):
            raise ValueError("Invalid crop or colored markup in the scoring region.")
        smoothed = gaussian_filter(pixels.mean(axis=2), ratio / 2)
        shape = tuple((np.asarray((height, width)) / ratio).astype(int))
        view = affine_transform(smoothed, np.eye(2) * ratio, output_shape=shape)
        reference = interior(np.asarray(crop["xy"]) / ratio, shape)
        yield f"{x}-{y}", view, reference, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--figure", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--annotations", type=Path, default=Path("results/mos2-visual-crops.json"))
    parser.add_argument("--weak-repair", action="store_true")
    parser.add_argument("--interior-repair", action="store_true")
    parser.add_argument("--screen-interior", action="store_true")
    parser.add_argument("--strict-screen", action="store_true")
    parser.add_argument("--balanced-screen", action="store_true")
    parser.add_argument("--contrast-screen", action="store_true")
    parser.add_argument("--shell-screen", action="store_true")
    parser.add_argument("--isolated-screen", action="store_true")
    parser.add_argument("--narrow-screen", action="store_true")
    parser.add_argument("--uniform-ring-screen", action="store_true")
    parser.add_argument("--inner-ring-screen", action="store_true")
    parser.add_argument("--outer-ring-screen", action="store_true")
    parser.add_argument("--wide-ring-screen", action="store_true")
    parser.add_argument("--weak-outer-screen", action="store_true")
    parser.add_argument("--tight-neighbor-screen", action="store_true")
    parser.add_argument("--short-ring-screen", action="store_true")
    parser.add_argument("--ring-decay-screen", action="store_true")
    parser.add_argument("--dual-ring-screen", action="store_true")
    parser.add_argument("--weak-inner-screen", action="store_true")
    parser.add_argument("--relaxed-generator", action="store_true")
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text())
    views = visual_views(args.archive, annotations) if args.archive else figure_views(args.figure, annotations)
    run(views, args.out, anchor=True,
        weak_repair=args.weak_repair, interior_repair=args.interior_repair,
        screen_interior=args.screen_interior, strict_screen=args.strict_screen,
        balanced_screen=args.balanced_screen,
        contrast_screen=args.contrast_screen, shell_screen=args.shell_screen,
        isolated_screen=args.isolated_screen, narrow_screen=args.narrow_screen,
        uniform_ring_screen=args.uniform_ring_screen, inner_ring_screen=args.inner_ring_screen,
        outer_ring_screen=args.outer_ring_screen,
        wide_ring_screen=args.wide_ring_screen, weak_outer_screen=args.weak_outer_screen,
        tight_neighbor_screen=args.tight_neighbor_screen, short_ring_screen=args.short_ring_screen, ring_decay_screen=args.ring_decay_screen, dual_ring_screen=args.dual_ring_screen, weak_inner_screen=args.weak_inner_screen, relaxed_generator=args.relaxed_generator)


if __name__ == "__main__":
    main()
