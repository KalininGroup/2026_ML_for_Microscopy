"""P2: robustness of the held-out U-Nets on the three OTHER microscopes (no training).

    python -I scripts/other_sem_eval.py --check-only   # step 2 only: mask check, writes mask_check.md
    python -I scripts/other_sem_eval.py                # mask check, inference, scoring, summary

Inputs: results/other_sem/manifest.csv and downloads.csv (from scripts/other_sem_fetch.py),
the fetched PNGs in data/other_sem/raw/ (untrusted: opened only as images, SHA256 checked
against downloads.csv first), the Helios NanoLab masks/images in data/raw/ and
data/processed/index.json, the trained outer models runs/outer_<S>/seed{0,1,2}/final.pt and
results/e1_seeds012/roi_results.csv (NanoLab comparison).

Rules this script keeps:
- No training, no fitting, no tuning. Masks are used only to score; no setting is chosen
  from them. The threshold (0.5), TTA (8 = 4 rotations x left-right flip, mean of sigmoid
  maps) and normalisation (z-score over the crop being predicted) are those of
  src/ours/predict.py, imported, not copied.
- Fold rule: the outer model of held-out specimen S (trained on the other two specimens'
  Helios NanoLab images) is applied only to images of S's regions; checked per checkpoint.
- Single-view inference only: one image in, one probability map out. No view fusion, and
  the NanoLab held-out cache in cache/probs is not read.
- Step 2 before scoring: each image's own mask is compared with the NanoLab mask of its
  region (frame shape, seven-class fractions, pixel identity, label/image offsets and an
  overlay). An image is resized by pixel_size_other / pixel_size_nanolab (image bilinear,
  mask nearest, as in training's augmentation) only if its frame is not registered to the
  NanoLab frame; otherwise it is used as is. Then the central 1024 x 1024 crop (the starter's
  rule) is taken; fractions are computed on that crop for prediction and mask alike.
- Memory: one model at a time, one image at a time on the GPU, torch.cuda.empty_cache()
  between models; waits while another process holds most of the GPU.
Writes results/other_sem/{mask_check.csv, mask_check.md, mask_check_overlay.png,
roi_results.csv, summary.md, summary.json} and cache/other_sem/<sem>/seed<k>/<file_id>.npy
(float16 fused probability maps).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ours.common import normalise_whole, run_dir, sha256_file  # noqa: E402
from ours.predict import TTA, load_model, tta_member_probs  # noqa: E402

SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
SEEDS = (0, 1, 2)
CROP = 1024
THRESHOLD = 0.5
TOL_PP = 5.0
SEM_SLUG = {"Helios G4 PFIB CXe": "helios_g4_pfib", "Zeiss Gemini": "zeiss_gemini", "VEGA3 XMH": "vega3_xmh"}
SEM_ORDER = ("Helios G4 PFIB CXe", "Zeiss Gemini", "VEGA3 XMH")
DET_ORDER = ("BSE", "SE", "InLens")
CARBIDE_RGB = (255, 0, 255)
OUT = ROOT / "results" / "other_sem"
CACHE = ROOT / "cache" / "other_sem"
GB = 1e9


# ----------------------------------------------------------------- loading


def read_palette(classes_txt: Path) -> dict[str, tuple[int, int, int]]:
    """The seven-class palette from the starter's Classes.txt (the carbide colour must match)."""
    pal = {name: tuple(int(v) for v in rgb.split(","))
           for name, rgb in re.findall(r'"(\w+)"\s*:\s*\(([\d\s,]+)\)', classes_txt.read_text())}
    if len(pal) != 7 or pal.get("EutecticCarbides_all") != CARBIDE_RGB:
        raise SystemExit(f"unexpected palette in {classes_txt}: {pal}")
    return pal


def load_gray(path: Path) -> tuple[np.ndarray, dict]:
    with Image.open(path) as im:
        mode = im.mode
        a = np.asarray(im)
    info = {"mode": mode}
    if a.dtype != np.uint8:
        raise SystemExit(f"{path}: dtype {a.dtype}, expected uint8")
    if a.ndim == 2:
        return a, info
    if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
        raise SystemExit(f"{path}: not a grayscale image stored as RGB(A)")
    info["alpha_min"] = int(a[..., 3].min()) if a.shape[-1] == 4 else None
    return np.ascontiguousarray(a[..., 0]), info


def load_mask_rgb(path: Path, palette: dict) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    allowed = {(r << 16) | (g << 8) | b for r, g, b in palette.values()}
    if not set(np.unique(packed).tolist()) <= allowed:
        raise SystemExit(f"{path}: colours outside the seven-class palette")
    return rgb


def class_fractions(rgb: np.ndarray, palette: dict) -> dict[str, float]:
    return {k: float(np.all(rgb == v, axis=-1).mean()) for k, v in palette.items()}


def central(a: np.ndarray, side: int = CROP):
    h, w = a.shape[:2]
    sh, sw = min(side, h), min(side, w)
    top, left = (h - sh) // 2, (w - sw) // 2  # the starter's prepare() rule
    return a[top: top + sh, left: left + sw], [top, left, sh, sw]


def verify_downloads(downloads: pd.DataFrame) -> None:
    for _, d in downloads.iterrows():
        p = ROOT / d.local_path
        if not p.exists():
            raise SystemExit(f"missing fetched file {p}")
        if hashlib.sha256(p.read_bytes()).hexdigest() != d.sha256:
            raise SystemExit(f"SHA256 mismatch for {p}")


# ------------------------------------------------- alignment (as label_alignment.py)

W_ALIGN = 768


def _centre(x):
    h, w = x.shape
    t, l = (h - W_ALIGN) // 2, (w - W_ALIGN) // 2
    return x[t: t + W_ALIGN, l: l + W_ALIGN]


def _edges(x):
    x = ndi.gaussian_filter(x.astype(float), 2)
    g = _centre(np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1)))
    return (g - g.mean()) / (g.std() + 1e-9)


def _offset(ref, mov):
    cc = np.fft.irfft2(np.fft.rfft2(ref) * np.conj(np.fft.rfft2(mov)), s=ref.shape) / ref.size
    dy, dx = np.unravel_index(np.argmax(cc), cc.shape)
    dy = dy - W_ALIGN if dy > W_ALIGN // 2 else dy
    dx = dx - W_ALIGN if dx > W_ALIGN // 2 else dx
    return int(dy), int(dx), float(cc.max()), float(cc[0, 0])


# --------------------------------------------------------------- step 2


def edge_fill_lines(img: np.ndarray) -> int:
    """Number of fully zero rows/columns counted inward from each frame edge."""
    n = 0
    for a in (img, img.T):
        nz = a.max(axis=1) > 0
        if not nz.any():
            return int(a.shape[0])
        n += int(np.argmax(nz)) + int(np.argmax(nz[::-1]))
    return n


def mask_check(manifest, downloads, index, palette):
    """Per fetched image: own mask vs the region's NanoLab mask; decides `resized`."""
    fetched = set(downloads[downloads.kind == "image"].file_id)
    rows = []
    for region in index:
        roi = region["roi"]
        nl_id = int(region["views"]["bse_high"]["file_id"])
        nl_rgb = load_mask_rgb(ROOT / "data/raw/Masks" / f"{nl_id}_Mask.png", palette)
        nl_frac = class_fractions(nl_rgb, palette)
        nl_lab_crop, _ = central(np.all(nl_rgb == CARBIDE_RGB, axis=-1))
        nl_img, _ = load_gray(ROOT / "data/raw/Images" / f"{nl_id}.png")
        nl_img_crop, _ = central(nl_img)
        le = _edges(nl_lab_crop.astype(float))
        ne = _edges(nl_img_crop)
        nl_dy, nl_dx, nl_peak, _ = _offset(le, ne)
        del nl_img
        for _, r in manifest[(manifest.roi == roi) & manifest.file_id.isin(fetched)].iterrows():
            fid = int(r.file_id)
            img, info = load_gray(ROOT / "data/other_sem/raw/Images" / f"{fid}.png")
            rgb = load_mask_rgb(ROOT / "data/other_sem/raw/Masks" / f"{fid}_Mask.png", palette)
            same_shape = rgb.shape == nl_rgb.shape
            identical = bool(same_shape and np.array_equal(rgb, nl_rgb))
            agree = float(np.all(rgb == nl_rgb, axis=-1).mean()) if same_shape else float("nan")
            frac = class_fractions(rgb, palette)
            img_crop, crop = central(img)
            lab_crop, _ = central(np.all(rgb == CARBIDE_RGB, axis=-1))
            dy, dx, peak, at0 = _offset(_edges(lab_crop.astype(float)), _edges(img_crop))
            idy, idx_, ipeak, _ = _offset(ne, _edges(img_crop))
            registered = bool(img.shape == rgb.shape[:2] and same_shape and identical)
            rows.append({
                "file_id": fid, "sem": r['sem'], "detector": r.detector, "dwell_cat": r.dwell_cat,
                "roi": roi, "specimen": r.specimen, "nanolab_mask_id": nl_id,
                "image_hw": f"{img.shape[0]}x{img.shape[1]}", "mask_hw": f"{rgb.shape[0]}x{rgb.shape[1]}",
                "nanolab_hw": f"{nl_rgb.shape[0]}x{nl_rgb.shape[1]}", "image_mode": info["mode"],
                "alpha_min": info.get("alpha_min"),
                "same_shape_as_nanolab": same_shape, "mask_identical_to_nanolab": identical,
                "pixel_agreement": agree,
                "carbide_own_pp": 100 * frac["EutecticCarbides_all"],
                "carbide_nanolab_pp": 100 * nl_frac["EutecticCarbides_all"],
                "max_class_diff_pp": 100 * max(abs(frac[k] - nl_frac[k]) for k in palette),
                "zero_share_frame": float((img == 0).mean()), "zero_share_crop": float((img_crop == 0).mean()),
                # fully zero rows/columns at the frame edges would be fill from a registration warp
                "zero_edge_lines": edge_fill_lines(img),
                "label_offset_dy": dy, "label_offset_dx": dx, "label_offset_peak": peak, "label_corr_at_zero": at0,
                "nanolab_label_offset_dy": nl_dy, "nanolab_label_offset_dx": nl_dx, "nanolab_label_offset_peak": nl_peak,
                "offset_to_nanolab_image_dy": idy, "offset_to_nanolab_image_dx": idx_, "offset_to_nanolab_image_peak": ipeak,
                "native_scale_factor": float(r.native_scale_factor),
                "registered_to_nanolab_frame": registered, "resized": not registered,
            })
            del img, rgb
        del nl_rgb
        gc.collect()
    return pd.DataFrame(rows)


def overlay_figure(manifest, downloads, index, palette, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rois = ("AsCast_Detail_Nital", "Q980_0h_WC_Overview_Nital", "Q980_9h_AC_Detail_Vilella", "AsCast_Overview_Vilella")
    fetched = set(downloads[downloads.kind == "image"].file_id)
    cols = [("Helios NanoLab", "BSE")] + [(s, d) for d in ("BSE", "SE") for s in SEM_ORDER]
    fig, axes = plt.subplots(len(rois), len(cols), figsize=(2.6 * len(cols), 2.8 * len(rois)))
    s = np.s_[384:640, 384:640]
    by_roi = {r["roi"]: r for r in index}
    for i, roi in enumerate(rois):
        nl_id = int(by_roi[roi]["views"]["bse_high"]["file_id"])
        nl_lab, _ = central(np.all(load_mask_rgb(ROOT / "data/raw/Masks" / f"{nl_id}_Mask.png", palette) == CARBIDE_RGB, axis=-1))
        for j, (sem, det) in enumerate(cols):
            ax = axes[i, j]
            ax.axis("off")
            if sem == "Helios NanoLab":
                img, _ = load_gray(ROOT / "data/raw/Images" / f"{nl_id}.png")
                title = f"NanoLab {det} high ({nl_id})"
            else:
                m = manifest[(manifest.roi == roi) & (manifest['sem'] == sem) & (manifest.detector == det)
                             & (manifest.dwell_cat == "high") & manifest.file_id.isin(fetched)]
                if m.empty:
                    ax.set_title(f"{SEM_SLUG[sem]} {det}: none", fontsize=7)
                    continue
                fid = int(m.file_id.iloc[0])
                img, _ = load_gray(ROOT / "data/other_sem/raw/Images" / f"{fid}.png")
                title = f"{SEM_SLUG[sem]} {det} high ({fid})"
            crop, _ = central(img)
            ax.imshow(crop[s], cmap="gray", vmin=0, vmax=255)
            ax.contour(nl_lab[s], levels=[0.5], colors="magenta", linewidths=0.6)
            ax.set_title(title, fontsize=7)
            del img
        axes[i, 0].text(-10, 128, roi, rotation=90, va="center", ha="right", fontsize=7)
    fig.suptitle("Central 256 px of the 1024 crop; magenta = NanoLab carbide outline of the region", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def write_mask_check_md(mc: pd.DataFrame, manifest: pd.DataFrame, path: Path) -> None:
    n = len(mc)
    lines = ["# P2 step 2: mask check (other microscopes vs Helios NanoLab)", "",
             f"Written {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by scripts/other_sem_eval.py, before any "
             "prediction or score of the other-microscope images. Per-image numbers: mask_check.csv. "
             "Overlay: mask_check_overlay.png.", ""]
    missing = manifest[~manifest.in_archive]
    lines += [f"Images checked: {n} (of {len(manifest)} in manifest.csv; not in the archive: "
              f"{', '.join(str(int(f)) for f in missing.file_id) or 'none'}).", ""]
    tab = mc.groupby(["sem", "detector"]).agg(
        images=("file_id", "size"), own_mask=("mask_hw", "size"),
        same_shape=("same_shape_as_nanolab", "sum"), identical=("mask_identical_to_nanolab", "sum"),
        max_class_diff_pp=("max_class_diff_pp", "max"))
    lines += ["| SEM | Detector | Images | Own mask file | Same frame shape as NanoLab | Mask pixel-identical to NanoLab mask | Max seven-class fraction difference (pp) |",
              "|---|---|---|---|---|---|---|"]
    for (sem, det), t in tab.iterrows():
        lines.append(f"| {sem} | {det} | {int(t.images)} | {int(t.own_mask)} | {int(t.same_shape)}/{int(t.images)} | "
                     f"{int(t.identical)}/{int(t.images)} | {t.max_class_diff_pp:.3f} |")
    all_reg = bool(mc.registered_to_nanolab_frame.all())
    lines += ["", "## Findings", ""]
    lines.append(f"- Every fetched image has its own mask file in the archive ({n}/{n}).")
    lines.append(f"- {int(mc.same_shape_as_nanolab.sum())}/{n} masks have the frame shape of the region's "
                 f"NanoLab mask, and {int(mc.mask_identical_to_nanolab.sum())}/{n} are pixel-identical to it "
                 "(so the seven-class fractions are identical too). Image and own mask always share the frame "
                 f"shape: {int((mc.image_hw == mc.mask_hw).sum())}/{n}.")
    lines.append("- So the per-image masks are not separate annotations: they are copies of the one "
                 "annotation of each region (WEKA plus expert correction, data/README.md; which microscope's "
                 "images it was drawn on is not stated), and all microscopes' images of a region were "
                 "registered (resampled) by the dataset authors into one common frame, the frame of the NanoLab "
                 "images used so far. The metadata pixel sizes are those of the native acquisitions "
                 f"(pixel_size_other / pixel_size_nanolab {mc.native_scale_factor.min():.3f}-"
                 f"{mc.native_scale_factor.max():.3f}); the registered frame's calibration is not given "
                 "(data/README.md), so it cannot be checked whether it keeps the NanoLab pixel size exactly.")
    ad = np.hypot(mc.label_offset_dy, mc.label_offset_dx)
    nd = np.hypot(mc.nanolab_label_offset_dy, mc.nanolab_label_offset_dx)
    idist = np.hypot(mc.offset_to_nanolab_image_dy, mc.offset_to_nanolab_image_dx)
    # A correlation peak further than 48 px or below 0.05 is treated as "no clear peak"
    # (blurred or noisy images, e.g. low-dwell VEGA3); such values are not offsets.
    clear_l = (ad <= 48) & (mc.label_offset_peak >= 0.05)
    clear_i = (idist <= 48) & (mc.offset_to_nanolab_image_peak >= 0.05)
    lines.append("- Registration quality, measured on images only where possible (edge cross-correlation on the "
                 "central 768 px of the 1024 crop, the method of scripts/label_alignment.py; descriptive, never "
                 "used to choose anything; a peak beyond 48 px or below 0.05 counts as no clear peak):")
    lines.append(f"  - offset of each image to the region's NanoLab bse_high image: clear peak for "
                 f"{int(clear_i.sum())}/{n}; among those median {idist[clear_i].median():.1f} px, 90th percentile "
                 f"{idist[clear_i].quantile(0.9):.1f} px, max {idist[clear_i].max():.1f} px; more than 10 px: "
                 f"{int((clear_i & (idist > 10)).sum())}.")
    lines.append(f"  - offset of each image to the region's label: clear peak for {int(clear_l.sum())}/{n}; median "
                 f"{ad[clear_l].median():.1f} px, 90th percentile {ad[clear_l].quantile(0.9):.1f} px, max "
                 f"{ad[clear_l].max():.1f} px. For comparison the NanoLab bse_high images of the same regions: "
                 f"median {nd.median():.1f} px, max {nd.max():.1f} px (E1 notes up to about 20 px).")
    for sem in sorted(mc["sem"].unique()):
        s = mc["sem"] == sem
        lines.append(f"  - {sem}: image-to-NanoLab-image median {idist[s & clear_i].median():.1f} px, max "
                     f"{idist[s & clear_i].max():.1f} px, no clear peak {int((s & ~clear_i).sum())}/{int(s.sum())}; "
                     f"image-to-label median {ad[s & clear_l].median():.1f} px, no clear peak "
                     f"{int((s & ~clear_l).sum())}/{int(s.sum())}.")
    big = mc[clear_i & (idist > 10)]
    if len(big):
        lines.append(f"  Images more than 10 px from the NanoLab image ({len(big)}): " + "; ".join(
            f"{int(b.file_id)} {SEM_SLUG[b['sem']]} {b.detector} {b.dwell_cat} {b.roi} "
            f"({b.offset_to_nanolab_image_dy:+d},{b.offset_to_nanolab_image_dx:+d}, peak {b.offset_to_nanolab_image_peak:.2f})"
            for _, b in big.iterrows()) + ". Offsets of this size lower IoU; a crop's area fraction moves much "
            "less (only through what enters or leaves the crop edge).")
    lines.append(f"- Fill from a registration warp: {int((mc.zero_edge_lines > 0).sum())}/{n} frames have fully "
                 f"zero rows or columns at the frame edge (max {int(mc.zero_edge_lines.max())} lines). Zero-valued "
                 f"pixels inside the image (black clipping, scattered through the frame rather than a border): "
                 f"share in the frame median {100 * mc.zero_share_frame.median():.2f}%, max "
                 f"{100 * mc.zero_share_frame.max():.2f}%; in the central 1024 crop median "
                 f"{100 * mc.zero_share_crop.median():.3f}%, max {100 * mc.zero_share_crop.max():.2f}%.")
    lines += ["", "## Decision", ""]
    if all_reg:
        lines.append("All checked frames are already in the NanoLab registered frame (same shape, identical "
                     "mask), so no image is resized (`resized = False` for all; the manifest's planned resize "
                     "'none' stands). The pixel size per image is recorded but not applied. Each image is scored "
                     "against its own mask file, which here equals the NanoLab mask of the region, on the same "
                     "central 1024 x 1024 crop as the NanoLab evaluation (index.json crop_yxhw).")
    else:
        bad = mc[~mc.registered_to_nanolab_frame]
        lines.append(f"{len(bad)} image(s) are not in the NanoLab frame and are resized by native_scale_factor "
                     f"(image bilinear, mask nearest) before the central crop: "
                     + ", ".join(str(int(f)) for f in bad.file_id) + ". All others are used as is.")
    lines += ["", "Consequence for interpretation: the reference is one annotation per region, the same for "
              "every microscope; any misregistration of an other-microscope image against it adds to that "
              "image's error. Errors therefore measure the model plus registration plus the shared label, "
              "not the model alone."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------- step 3/4


def prepare_image(fid: int, mc_row, palette) -> tuple[np.ndarray, np.ndarray, list, list]:
    img, _ = load_gray(ROOT / "data/other_sem/raw/Images" / f"{fid}.png")
    rgb = load_mask_rgb(ROOT / "data/other_sem/raw/Masks" / f"{fid}_Mask.png", palette)
    if img.shape != rgb.shape[:2]:
        raise SystemExit(f"{fid}: image {img.shape} and mask {rgb.shape} frames differ")
    if mc_row["resized"]:
        f = float(mc_row["native_scale_factor"])
        h, w = img.shape
        size = (max(1, round(w * f)), max(1, round(h * f)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST_EXACT)
    frame_hw = list(img.shape)
    lab = np.all(rgb == CARBIDE_RGB, axis=-1)
    img_c, crop = central(img)
    lab_c, crop2 = central(lab)
    assert crop == crop2
    return np.ascontiguousarray(img_c), np.ascontiguousarray(lab_c), crop, frame_hw


def wait_for_gpu(min_free_gb: float, max_wait_s: int = 3600) -> None:
    import torch

    t0 = time.time()
    while True:
        free, total = torch.cuda.mem_get_info()
        if free / GB >= min_free_gb:
            print(f"GPU free {free / GB:.2f} of {total / GB:.2f} GB", flush=True)
            return
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"GPU still busy after {max_wait_s} s ({free / GB:.2f} GB free); giving up")
        print(f"GPU busy ({free / GB:.2f} GB free < {min_free_gb}); waiting 60 s", flush=True)
        time.sleep(60)


def infer(manifest, mc, index, palette, args) -> pd.DataFrame:
    import torch

    use_cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    dev = torch.device(args.device if use_cuda else "cpu")
    specimen_of = {r["roi"]: r["specimen"] for r in index}
    nl_crop = {r["roi"]: r["crop_yxhw"] for r in index}
    meta = manifest.set_index("file_id")
    mcx = mc.set_index("file_id")
    records = []
    for specimen in SPECIMENS:
        fold = f"outer_{specimen}"
        fids = [int(f) for f in mc.file_id if meta.loc[f, "specimen"] == specimen]
        # Prepare this specimen's crops once (about 2 MB per image).
        prepared = {}
        for fid in fids:
            img_c, lab_c, crop, frame_hw = prepare_image(fid, mcx.loc[fid], palette)
            if not mcx.loc[fid, "resized"] and crop != nl_crop[meta.loc[fid, "roi"]]:
                raise SystemExit(f"{fid}: crop {crop} != NanoLab crop {nl_crop[meta.loc[fid, 'roi']]}")
            prepared[fid] = (img_c, lab_c, crop, frame_hw)
        for seed in SEEDS:
            final = run_dir(ROOT / "runs", fold, seed) / "final.pt"
            if use_cuda:
                wait_for_gpu(args.min_gpu_free_gb)
            model, ck = load_model(final, dev)
            if ck["fold"] != fold or ck["seed"] != seed:
                raise SystemExit(f"{final} is fold {ck['fold']} seed {ck['seed']}")
            trained_specimens = {specimen_of[r] for r in ck["config"]["training_rois"]}
            if specimen in trained_specimens or trained_specimens != set(SPECIMENS) - {specimen}:
                raise SystemExit(f"{final}: trained on {trained_specimens}, refusing for {specimen}")
            sha = sha256_file(final)

            def model_fn(inp):
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                    return model(inp)

            t0 = time.perf_counter()
            with torch.inference_mode():
                for fid in fids:
                    r = meta.loc[fid]
                    if r.specimen != specimen:  # fold rule, again at the point of use
                        raise SystemExit("fold rule violated")
                    img_c, lab_c, crop, frame_hw = prepared[fid]
                    x = torch.from_numpy(normalise_whole(img_c))[None, None].to(dev)
                    members = tta_member_probs(model_fn, x, args.tta_batch)[:, 0]  # (8, H, W)
                    member_frac = [float((m > THRESHOLD).float().mean()) for m in members]
                    fused16 = members.mean(0).cpu().numpy().astype(np.float16)
                    del x, members
                    out_dir = CACHE / SEM_SLUG[r['sem']] / f"seed{seed}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    np.save(out_dir / f"{fid}.npy", fused16, allow_pickle=False)
                    p = fused16.astype(np.float32)  # every number from exactly what is cached
                    mask = p > THRESHOLD
                    pred = float(mask.mean())
                    ref = float(lab_c.mean())
                    inter = np.count_nonzero(mask & lab_c)
                    union = np.count_nonzero(mask | lab_c)
                    records.append({
                        "seed": seed, "fold": fold, "specimen": specimen, "roi": r.roi,
                        "sem": r['sem'], "detector": r.detector, "voltage": int(r.voltage),
                        "dwell_s": float(r.dwell_s), "dwell_cat": r.dwell_cat,
                        "magnification": int(r.magnification), "pixel_size": float(r.pixel_size_m),
                        "pixel_size_nanolab": float(r.pixel_size_nanolab_m),
                        "resized": bool(mcx.loc[fid, "resized"]),
                        "frame_h": frame_hw[0], "frame_w": frame_hw[1],
                        "crop_top": crop[0], "crop_left": crop[1], "crop_h": crop[2], "crop_w": crop[3],
                        "predicted_fraction": pred, "reference_fraction": ref,
                        "error_pp": abs(pred - ref) * 100, "signed_error_pp": (pred - ref) * 100,
                        "tta_spread_pp": float(np.std(member_frac)) * 100,
                        "uncertain_share": float(((p > 0.3) & (p < 0.7)).mean()),
                        "threshold_sensitivity_pp": (float((p > 0.4).mean()) - float((p > 0.6).mean())) * 100,
                        "iou": inter / union if union else 1.0,
                        "zero_share_crop": float((img_c == 0).mean()),
                        "file_id": fid, "checkpoint_sha256": sha,
                    })
                    rr = records[-1]
                    print(f"{fold:17s} s{seed} {fid:4d} {SEM_SLUG[r['sem']]:15s} {r.detector:6s} {r.dwell_cat:4s} "
                          f"{r.roi:28s} pred {pred:.3f} ref {ref:.3f} err {rr['error_pp']:5.2f} "
                          f"spread {rr['tta_spread_pp']:.2f}", flush=True)
            print(f"{fold} seed {seed}: {len(fids)} images in {time.perf_counter() - t0:.0f} s", flush=True)
            del model, ck
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
        del prepared
        gc.collect()
    return pd.DataFrame(records)


# ----------------------------------------------------------------- step 5


def macro(df: pd.DataFrame, key: str) -> float:
    """Mean over the rows of each specimen, then over specimens (E1's weighting)."""
    return float(df.groupby("specimen")[key].mean().mean())


def per_seed(df: pd.DataFrame, key="error_pp") -> list[float]:
    return [macro(df[df.seed == s], key) for s in SEEDS if (df.seed == s).any()]


def fmt_seeds(vals) -> str:
    return f"{np.mean(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"


def within(df) -> str:
    return f"{int((df.error_pp <= TOL_PP).sum())}/{len(df)}"


def summarise(res: pd.DataFrame, mc: pd.DataFrame, manifest: pd.DataFrame, e1: pd.DataFrame, path_md: Path, path_json: Path):
    e1 = e1[e1.seed.isin(SEEDS)]
    nano = {v: e1[e1.view == v] for v in ("bse_low", "bse_high", "se_low", "se_high")}
    lines = ["# P2: held-out U-Nets on three other microscopes (Helios G4 PFIB CXe, Zeiss Gemini, VEGA3 XMH)", ""]
    lines += [f"Evaluated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by scripts/other_sem_eval.py. No training, no "
              "tuning; masks only score. Each image is predicted only by the three outer models (seeds 0-2) "
              "of its own specimen's fold, i.e. models trained on the other two specimens' Helios NanoLab "
              "10 kV BSE/SE images. Prediction = p > 0.5 of the mean sigmoid map over 8 test-time transforms, "
              "per-image z-score, central 1024 x 1024 crop of the registered frame (no resizing, see "
              "mask_check.md). Per-image rows: roi_results.csv.", ""]
    n_img = res.file_id.nunique()
    lines += [f"Images: {n_img} ({len(res)} image-seed records). 10 kV only. Missing from the archive: "
              f"{', '.join(str(int(f)) for f in manifest[~manifest.in_archive].file_id) or 'none'}.", ""]

    # Dwell values per SEM x detector.
    dw = res.groupby(["sem", "detector", "dwell_cat"]).dwell_s.agg(lambda s: sorted(set(np.round(s * 1e6, 3))))
    lines += ["## Error by microscope, detector and dwell", "",
              "MAE = mean |predicted - reference| fraction in pp, averaged over regions within a specimen, then "
              "over specimens (as E1), per seed; shown as mean over seeds 0-2 (min-max). Within 5 pp: images "
              "with error <= 5 pp, all three seeds pooled. Mean signed error: same weighting, mean over seeds. "
              "NanoLab: results/e1_seeds012, same detector and dwell class (BSE vs bse_low/bse_high, SE vs "
              "se_low/se_high). NanoLab dwell: low 0.3 or 0.5 us, high 10 us.", "",
              "| SEM | Detector | Dwell class (us) | Regions | MAE pp | Within 5 pp | Mean signed pp | NanoLab view | NanoLab MAE pp | NanoLab within 5 pp |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    for sem in SEM_ORDER:
        for det in DET_ORDER:
            for cat in ("low", "high"):
                d = res[(res['sem'] == sem) & (res.detector == det) & (res.dwell_cat == cat)]
                if d.empty:
                    continue
                mae = per_seed(d)
                bias = per_seed(d, "signed_error_pp")
                view = f"{det.lower()}_{cat}" if det in ("BSE", "SE") else None
                nmae = per_seed(nano[view]) if view else None
                row = {"sem": sem, "detector": det, "dwell_cat": cat,
                       "dwell_us": dw.loc[(sem, det, cat)], "regions": int(d.roi.nunique()),
                       "mae_mean": float(np.mean(mae)), "mae_min": min(mae), "mae_max": max(mae),
                       "within5": within(d), "signed_mean": float(np.mean(bias)),
                       "nanolab_view": view, "nanolab_mae_mean": float(np.mean(nmae)) if nmae else None,
                       "nanolab_within5": within(nano[view]) if view else None}
                table.append(row)
                lines.append(f"| {sem} | {det} | {cat} {'/'.join(str(x) for x in row['dwell_us'])} | {row['regions']} | "
                             f"{fmt_seeds(mae)} | {row['within5']} | {row['signed_mean']:+.2f} | {view or 'none (no NanoLab InLens in E1)'} | "
                             f"{fmt_seeds(nmae) if nmae else 'n/a'} | {row['nanolab_within5'] or 'n/a'} |")
    lines += ["", "Both dwells together (each region contributes its low and high image):", "",
              "| SEM | Detector | Images | MAE pp | Within 5 pp | NanoLab same detector, both dwells: MAE pp | Within 5 pp |",
              "|---|---|---|---|---|---|---|"]
    combined = []
    for sem in SEM_ORDER:
        for det in DET_ORDER:
            d = res[(res['sem'] == sem) & (res.detector == det)]
            if d.empty:
                continue
            mae = per_seed(d)
            if det in ("BSE", "SE"):
                nd = pd.concat([nano[f"{det.lower()}_low"], nano[f"{det.lower()}_high"]])
                nmae = per_seed(nd)
                ntxt, nw = fmt_seeds(nmae), within(nd)
            else:
                ntxt, nw = "n/a", "n/a"
            combined.append({"sem": sem, "detector": det, "images": int(d.file_id.nunique()),
                             "mae_mean": float(np.mean(mae)), "within5": within(d)})
            lines.append(f"| {sem} | {det} | {d.file_id.nunique()} | {fmt_seeds(mae)} | {within(d)} | {ntxt} | {nw} |")
    allm = per_seed(res)
    lines += ["", f"All other-microscope images together: MAE {fmt_seeds(allm)} pp, within 5 pp {within(res)}.", ""]

    # Per region worst cases.
    img_mean = res.groupby(["file_id", "sem", "detector", "dwell_cat", "roi"]).agg(
        error_pp=("error_pp", "mean"), signed=("signed_error_pp", "mean"),
        iou=("iou", "mean")).reset_index().sort_values("error_pp", ascending=False)
    lines += ["Largest errors (mean over seeds):", "",
              "| File | SEM | Detector | Dwell | Region | Error pp | Signed pp | IoU |", "|---|---|---|---|---|---|---|---|"]
    for _, r in img_mean.head(10).iterrows():
        lines.append(f"| {int(r.file_id)} | {r['sem']} | {r.detector} | {r.dwell_cat} | {r.roi} | {r.error_pp:.2f} | {r.signed:+.2f} | {r.iou:.3f} |")
    reg = res.groupby(["specimen", "roi"]).error_pp.mean().reset_index().sort_values("error_pp", ascending=False)
    lines += ["", "Mean error per region (all microscopes, detectors, dwells, seeds): " + "; ".join(
        f"{r.roi} {r.error_pp:.1f}" for _, r in reg.iterrows()) + " pp.", ""]

    # Features.
    feats = [("tta_spread_pp", "TTA spread (std of the 8 member fractions, pp)"),
             ("uncertain_share", "uncertain share (0.3 < p < 0.7)"),
             ("threshold_sensitivity_pp", "threshold sensitivity f(p>0.4) - f(p>0.6), pp")]
    bad = res.error_pp > TOL_PP
    lines += ["## Do the label-free features flag the bad images?", "",
              f"Bad = error > {TOL_PP:g} pp. Records = image x seed (each seed's own map and features). "
              f"Top third = the third of records with the largest feature value (pooled over all microscopes, "
              f"detectors and seeds; by chance about one third of the bad records would fall there). Spearman = "
              f"rank correlation of the feature with error_pp. No p-values: records share regions (12), "
              f"specimens (3) and models, so they are far from independent.", "",
              f"Bad records: {int(bad.sum())}/{len(res)} (images bad in all three seeds: "
              f"{int((res.assign(b=bad).groupby('file_id').b.sum() == 3).sum())}/{n_img}).", "",
              "| Feature | Bad records in top third | Top-third records that are bad | Spearman with error (pooled) | Spearman per seed (0, 1, 2) |",
              "|---|---|---|---|---|"]
    feat_out = {}
    for key, name in feats:
        cut = res[key].quantile(2 / 3)
        top = res[key] > cut
        rho = float(spearmanr(res[key], res.error_pp).statistic)
        rhos = [float(spearmanr(res[res.seed == s][key], res[res.seed == s].error_pp).statistic) for s in SEEDS]
        feat_out[key] = {"top_third_cut": float(cut), "bad_in_top": int((bad & top).sum()), "bad": int(bad.sum()),
                         "top": int(top.sum()), "bad_share_of_top": float((bad & top).sum() / max(1, top.sum())),
                         "spearman": rho, "spearman_per_seed": rhos}
        lines.append(f"| {name} | {int((bad & top).sum())}/{int(bad.sum())} | {int((bad & top).sum())}/{int(top.sum())} | "
                     f"{rho:+.2f} | {', '.join(f'{x:+.2f}' for x in rhos)} |")
    # Same per SEM (pooled seeds) for the spread and spearman to show whether ranking holds within a microscope.
    lines += ["", "Within each microscope (seeds pooled): bad records in that microscope's own top third, and Spearman:", "",
              "| SEM | Bad records | " + " | ".join(n.split(" (")[0] for _, n in feats) + " |",
              "|---|---|" + "---|" * len(feats)]
    for sem in SEM_ORDER:
        d = res[res['sem'] == sem]
        b = d.error_pp > TOL_PP
        cells = []
        for key, _ in feats:
            top = d[key] > d[key].quantile(2 / 3)
            cells.append(f"{int((b & top).sum())}/{int(b.sum())} in top third, rho {spearmanr(d[key], d.error_pp).statistic:+.2f}")
        lines.append(f"| {sem} | {int(b.sum())}/{len(d)} | " + " | ".join(cells) + " |")
    # Signed: do features track over- or under-segmentation?
    lines += ["", "Spearman of each feature with the signed error (pooled): " + "; ".join(
        f"{n.split(' (')[0]} {spearmanr(res[k], res.signed_error_pp).statistic:+.2f}" for k, n in feats) + ".", ""]

    # Limitations.
    dwell_txt = "; ".join(f"{s}: low {', '.join(str(x) for x in dw.loc[(s, 'BSE', 'low')])} us, high "
                          f"{', '.join(str(x) for x in dw.loc[(s, 'BSE', 'high')])} us" for s in SEM_ORDER)
    lines += ["## Limitations", "",
              "- Only 10 kV images were used. The NanoLab training images were also 10 kV, so voltage is held "
              "fixed; 5 and 20 kV were not tested.",
              f"- Dwell differs from NanoLab: {dwell_txt} (NanoLab low 0.3/0.5 us, high 10 us). Beam current, "
              "working distance, gun (VEGA3 has a tungsten gun) and detector hardware also differ, so a "
              "difference from NanoLab cannot be attributed to any one setting.",
              "- InLens has no NanoLab comparison in E1 (the models were trained on BSE and SE only).",
              "- No resizing was done: the archive frames are already registered to the NanoLab frame (identical "
              "frame shapes and masks, mask_check.md). The metadata pixel sizes describe native acquisitions "
              "(other microscopes 13-17 nm Detail, 67-74 nm Overview vs NanoLab 19.2 / 104.2 nm), so the "
              "registered images were resampled by the dataset authors (method unknown). If the registered "
              "frame keeps the NanoLab pixel size (its calibration is not given), the other microscopes' images "
              "were downsampled about 1.4-1.55x (Overview) and 1.15-1.45x (Detail), which changes texture, "
              "sharpness and noise compared with a native acquisition at NanoLab pixel size.",
              "- The masks are shared: every other-microscope image is scored against the single annotation of "
              "its region (WEKA plus expert correction; the microscope it was drawn on is not stated). Errors include "
              "residual misregistration between the other microscope's image and that label "
              "(offsets in mask_check.md) and the NanoLab view-to-label offsets already noted in E1.",
              "- 12 regions from 3 specimens; the same regions appear on every microscope, so images are not "
              "independent samples, and the three seeds share data. Counts and rank correlations are "
              "descriptive; no p-values are given.",
              "- The top-third rule is defined on this same set of records (pooled), so it describes ranking, "
              "not a deployable threshold; a threshold fitted on NanoLab data was not tested here.",
              "- The NanoLab comparison uses E1's crops and the same 1024 window; the other-microscope crops "
              "cover the same registered area (same crop_yxhw). Some other-microscope images clip to black "
              f"(zero-valued pixels up to {100 * res.zero_share_crop.max():.2f}% of a crop), which NanoLab crops "
              "rarely do.",
              ]
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path_json.write_text(json.dumps({
        "evaluated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "images": int(n_img), "records": int(len(res)),
        "by_sem_detector_dwell": table, "by_sem_detector": combined,
        "all_mae_per_seed": allm, "features": feat_out, "tolerance_pp": TOL_PP, "threshold": THRESHOLD,
        "tta_members": len(TTA),
    }, indent=2, default=lambda o: o if not isinstance(o, np.generic) else o.item()) + "\n", encoding="utf-8")


# -------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check-only", action="store_true", help="step 2 only")
    ap.add_argument("--summary-only", action="store_true", help="rebuild summary.md from roi_results.csv")
    ap.add_argument("--tta-batch", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=3.0)
    ap.add_argument("--min-free-gb", type=float, default=8.0, help="stop if the cache drive has less free")
    args = ap.parse_args(argv)

    manifest = pd.read_csv(OUT / "manifest.csv")
    downloads = pd.read_csv(OUT / "downloads.csv")
    index = json.loads((ROOT / "data/processed/index.json").read_text())["regions"]
    palette = read_palette(ROOT / "data/raw/Classes.txt")
    e1 = pd.read_csv(ROOT / "results/e1_seeds012/roi_results.csv")

    if args.summary_only:
        res = pd.read_csv(OUT / "roi_results.csv")
        mc = pd.read_csv(OUT / "mask_check.csv")
        summarise(res, mc, manifest, e1, OUT / "summary.md", OUT / "summary.json")
        print(f"wrote {OUT / 'summary.md'}")
        return 0

    if not set(downloads.file_id) <= set(manifest.file_id):
        raise SystemExit("downloads.csv has files outside the fixed manifest")
    verify_downloads(downloads)
    print(f"verified {len(downloads)} fetched files (SHA256)", flush=True)

    mc = mask_check(manifest, downloads, index, palette)
    mc.to_csv(OUT / "mask_check.csv", index=False)
    write_mask_check_md(mc, manifest, OUT / "mask_check.md")
    overlay_figure(manifest, downloads, index, palette, OUT / "mask_check_overlay.png")
    print(f"mask check: {len(mc)} images, registered {int(mc.registered_to_nanolab_frame.sum())}, "
          f"identical masks {int(mc.mask_identical_to_nanolab.sum())}; wrote {OUT / 'mask_check.md'}", flush=True)
    if args.check_only:
        return 0

    need = len(mc) * len(SEEDS) * CROP * CROP * 2
    free = shutil.disk_usage(ROOT).free
    if free - need < args.min_free_gb * GB:
        raise SystemExit(f"stop: {free / GB:.2f} GB free; cache needs {need / GB:.2f} GB; floor {args.min_free_gb} GB")
    res = infer(manifest, mc, index, palette, args)
    res = res.sort_values(["seed", "specimen", "roi", "sem", "detector", "dwell_cat"]).reset_index(drop=True)
    res.to_csv(OUT / "roi_results.csv", index=False)
    summarise(res, mc, manifest, e1, OUT / "summary.md", OUT / "summary.json")
    print(f"wrote {OUT / 'roi_results.csv'} and {OUT / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
