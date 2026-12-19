"""Task: material classes per sample, with how stable they are and what other channels say.

- brass: EDS spectral cube (90 x 90 pixels). Features: the Zn share of the Cu + Zn K-alpha counts.
  k-means against an Otsu threshold (baseline), against counting noise, and against NMF of the cube.
- wire: the four stored element maps (Cu, Nb, Sn, Ta) on the 60 um field. k-means against an
  Otsu threshold on Cu.
- polymer: no usable EDS contrast (shown here with the C, O and Al windows of the cube), so the
  classes come from FIRE stiffness and adhesion. This is NOT an EDS classification; the BSD sum
  is the independent check.

For each: class fractions over seeds and numbers of classes, agreement between centres fitted
on the left and right halves of the field, how compact the classes are in space, and the
difference of independent channels between the classes. Class maps go to ``data/derived/phases``.

Run:  PYTHONPATH=src python scripts/classify_phases.py data/raw [--stacks data/derived/stacks] [--out outputs/classify_phases.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from register_fields import extent
from scipy import ndimage
from skimage.filters import threshold_otsu

from corrscope import phases, provenance, register

SEEDS = tuple(range(10))


def left_half(shape: tuple[int, int], valid: np.ndarray) -> np.ndarray:
    cols = np.indices(shape)[1]
    c = np.nonzero(valid.any(axis=0))[0]
    return (cols < (c.min() + c.max() + 1) / 2)[valid]


def same_neighbour(labels: np.ndarray, valid: np.ndarray) -> dict:
    """Share of neighbouring pixel pairs with the same class, and what unrelated pixels would give."""
    pairs_h = valid[:, 1:] & valid[:, :-1]
    pairs_v = valid[1:] & valid[:-1]
    same = (labels[:, 1:] == labels[:, :-1])[pairs_h].sum() + (labels[1:] == labels[:-1])[pairs_v].sum()
    frac = np.bincount(labels[valid]) / valid.sum()
    return {"observed": round(float(same / (pairs_h.sum() + pairs_v.sum())), 4), "if_pixels_were_unrelated": round(float((frac**2).sum()), 4)}


def class_contrast(labels: np.ndarray, valid: np.ndarray, channels: dict[str, np.ndarray], k: int) -> dict:
    """Mean of each channel per class, in units of the channel's standard deviation (field mean removed)."""
    out = {}
    for name, a in channels.items():
        ok = valid & np.isfinite(a)
        if ok.sum() < 200:
            continue
        z = (a - a[ok].mean()) / a[ok].std()
        out[name] = {"pixels": int(ok.sum()), "class_means_in_sd": [round(float(z[ok & (labels == j)].mean()), 3) if (ok & (labels == j)).sum() > 20 else None for j in range(k)]}
    return out


def cluster_report(x: np.ndarray, valid: np.ndarray, shape: tuple[int, int], k_main: int, baseline_channel: np.ndarray | None) -> tuple[dict, np.ndarray]:
    stab = phases.stability(x, ks=(2, 3, 4, 5), seeds=SEEDS, halves=left_half(shape, valid))
    labels_flat, centres, _ = phases.kmeans(x, k_main, seed=0)
    labels = np.full(shape, -1)
    labels[valid] = labels_flat
    report = {"classes_used": k_main, "centres_scaled_features": centres.round(3).tolist(), "by_number_of_classes": stab,
              "neighbours_same_class": same_neighbour(labels, valid)}
    if baseline_channel is not None:
        cut = threshold_otsu(baseline_channel[valid])
        report["baseline_otsu_threshold"] = {"fraction_above": round(float((baseline_channel[valid] > cut).mean()), 4),
                                             "agreement_with_2_classes": round(phases.agreement(phases.kmeans(x, 2, seed=0)[0], (baseline_channel[valid] > cut).astype(int)), 4),
                                             "kappa_with_2_classes": round(phases.kappa(phases.kmeans(x, 2, seed=0)[0], (baseline_channel[valid] > cut).astype(int)), 4)}
    return report, labels


def brass(raw: Path, stacks: Path, out_dir: Path) -> dict:
    base = next(iter(sorted(raw.glob("*Brass*/*/data/Brass"))))
    cube = np.load(base / "EDS/eds_spectral_cube_counts.npy")
    energy = np.load(base / "EDS/eds_spectral_energy_eV.npy")
    cu = cube[:, :, np.abs(energy - 8046) <= 100].sum(axis=2)
    zn = cube[:, :, np.abs(energy - 8637) <= 100].sum(axis=2)
    share = zn / (cu + zn)
    valid = np.ones(share.shape, dtype=bool)
    report, labels = cluster_report(phases.robust_scale(share)[valid][:, None], valid, share.shape, 2, share)
    sigma = np.sqrt(share.mean() * (1 - share.mean()) / (cu + zn).mean())
    means = [float(share[labels == j].mean()) for j in range(2)]
    report["zn_share"] = {"mean": round(float(share.mean()), 4), "sd_observed": round(float(share.std()), 4), "sd_expected_from_counting": round(float(sigma), 4),
                          "class_means": [round(m, 4) for m in means], "class_separation_in_counting_sd": round((means[1] - means[0]) / float(sigma), 2),
                          "counts_per_pixel_cu_plus_zn": round(float((cu + zn).mean()), 1)}
    # the same after averaging 3 x 3 EDS pixels: counting noise drops by 3, real structure larger than a pixel stays
    smooth = ndimage.uniform_filter(zn, 3) / ndimage.uniform_filter(cu + zn, 3)
    report["zn_share_3x3_average"] = {"sd_observed": round(float(smooth.std()), 4), "sd_expected_from_counting": round(float(sigma) / 3, 4)}
    report_smooth, labels_smooth = cluster_report(phases.robust_scale(smooth)[valid][:, None], valid, share.shape, 2, smooth)
    report["classes_from_3x3_average"] = {k: report_smooth[k] for k in ("by_number_of_classes", "neighbours_same_class", "baseline_otsu_threshold")}
    # NMF of the spectra between 0.5 and 10.5 keV, 40 eV bins
    keep = (energy >= 500) & (energy < 10500)
    spectra = cube[:, :, keep]
    n = spectra.shape[2] // 4 * 4
    v = spectra[:, :, :n].reshape(-1, n // 4, 4).sum(axis=2)
    e_axis = energy[keep][:n].reshape(-1, 4).mean(axis=1)
    report["nmf"] = {}
    for k in (2, 3):
        runs = [phases.nmf(v, k, seed=s) for s in (0, 1, 2)]
        w, h, residual = runs[0]
        shares = [r[0] / r[0].sum(axis=1, keepdims=True) for r in runs]  # abundance shares per pixel, per seed
        rows = []
        for j in range(k):
            part = shares[0][:, j]
            best_match = [max(abs(float(np.corrcoef(part, other[:, m])[0, 1])) for m in range(k)) for other in shares[1:]]
            rows.append({"mean_share": round(float(part.mean()), 4), "strongest_bins_eV": [int(t) for t in e_axis[np.argsort(-h[j])[:3]]],
                         "r_with_zn_share": round(float(np.corrcoef(part, share.ravel())[0, 1]), 3),
                         "r_with_total_counts": round(float(np.corrcoef(part, cube.sum(axis=2).ravel())[0, 1]), 3),
                         "lowest_abs_r_with_best_match_in_other_seeds": round(min(best_match), 3)})
        report["nmf"][str(k)] = {"relative_residual": round(residual, 4), "components": rows}
    # put the class map on the stack grid with the same placement as the EDS channels, then compare channels
    ch = dict(np.load(stacks / "brass.npz"))
    meta = json.loads((stacks / "brass.json").read_text())
    eds_extent = extent(base / "EDS/eds_Cu_element_map.json")
    sem_extent = extent(base / "SEM_BSD_AFM/bsd_NE.json")
    on_stack = {}
    for name, lab in (("classes", labels), ("classes_3x3", labels_smooth)):
        placed = register.shift_map(register.place((lab == 1).astype(float), eds_extent, (1000, 1000), sem_extent), *meta["eds_shift_sem_px"])
        binned = register.bin_mean(placed, 4)
        on_stack[name] = np.where(np.isfinite(binned), (binned > 0.5).astype(float), np.nan)
    stack_valid = np.isfinite(on_stack["classes_3x3"])
    stack_labels = np.where(stack_valid, on_stack["classes_3x3"], 0).astype(int)
    independent = {k: ch[k] for k in ("bsd_sum", "se", "bsd_slope_abs", "afm", "eds_total")}
    report["other_channels_by_class_3x3"] = class_contrast(stack_labels, stack_valid, independent, 2)
    np.savez_compressed(out_dir / "brass.npz", **{k: v.astype(np.float32) for k, v in on_stack.items()}, eds_grid_classes=labels, eds_grid_classes_3x3=labels_smooth)
    return report


def wire(stacks: Path, out_dir: Path) -> dict:
    ch = dict(np.load(stacks / "wire60.npz"))
    names = ["eds_cu", "eds_nb", "eds_sn", "eds_ta"]
    valid = np.all([np.isfinite(ch[n]) for n in names], axis=0)
    x = np.column_stack([ch[n][valid] for n in names])
    report, labels = cluster_report(x, valid, valid.shape, 3, ch["eds_cu"])
    report["features"] = "the four maps as stored (each 0 to 1), no further scaling"
    report["element_means_by_class"] = {n: [round(float(ch[n][labels == j].mean()), 3) for j in range(3)] for n in names}
    for k in (4, 5):  # is there a Ta class, and how large?
        lab, _, _ = phases.kmeans(x, k, seed=0)
        full = np.full(valid.shape, -1)
        full[valid] = lab
        report[f"element_means_by_class_{k}"] = {n: [round(float(ch[n][full == j].mean()), 3) for j in range(k)] for n in names}
    report["other_channels_by_class"] = class_contrast(labels, valid, {k: ch[k] for k in ("se", "afm", "afm_repeat", "afm_phase")}, 3)
    np.savez_compressed(out_dir / "wire60.npz", classes=np.where(valid, labels, np.nan).astype(np.float32))
    # the same centres label the 20 um AFM footprint at its finer pixel (80 nm)
    fine = dict(np.load(stacks / "wire20.npz"))
    valid20 = np.all([np.isfinite(fine[n]) for n in names], axis=0)
    labels20 = np.full(valid20.shape, np.nan)
    labels20[valid20] = phases.assign(np.column_stack([fine[n][valid20] for n in names]), phases.kmeans(x, 3, seed=0)[1])
    report["wire20_fractions_with_the_same_centres"] = phases.fractions(labels20[valid20].astype(int), 3)
    np.savez_compressed(out_dir / "wire20.npz", classes=labels20.astype(np.float32))
    return report


def polymer(name: str, stacks: Path, out_dir: Path) -> dict:
    ch = dict(np.load(stacks / f"{name}.npz"))
    names = ["fire_stiffness", "fire_adhesion"]
    valid = np.all([np.isfinite(ch[n]) for n in names], axis=0)
    x = np.column_stack([phases.robust_scale(ch[n])[valid] for n in names])
    report, labels = cluster_report(x, valid, valid.shape, 2, ch["fire_stiffness"])
    report["note"] = "classes from FIRE stiffness (log10) and adhesion, uncalibrated; not an EDS classification"
    # repeat scan: label the retrace maps with the centres fitted on the trace maps
    _, centres, _ = phases.kmeans(x, 2, seed=0)
    lo_hi = [np.nanpercentile(ch[n], [5, 50, 95]) for n in names]
    x_re = np.column_stack([((ch[f"{n}_retrace"] - m) / (hi - lo))[valid] for n, (lo, m, hi) in zip(names, lo_hi, strict=True)])
    report["agreement_trace_vs_retrace"] = round(float(np.mean(phases.assign(x_re, centres) == labels[valid])), 4)
    report["kappa_trace_vs_retrace"] = round(phases.kappa(phases.assign(x_re, centres), labels[valid]), 4)
    report["other_channels_by_class"] = class_contrast(labels, valid, {k: ch[k] for k in ("bsd_sum", "se", "afm", "bsd_slope_abs")}, 2)
    # the fast, independent alternative that covers the whole SEM field: a threshold on the BSD sum
    bsd = ndimage.gaussian_filter(np.nan_to_num(ch["bsd_sum"], nan=float(np.nanmedian(ch["bsd_sum"]))), 1.0)
    cut = threshold_otsu(bsd[np.isfinite(ch["bsd_sum"])])
    report["bsd_sum_threshold_vs_fire_classes"] = {"agreement_in_afm_field": round(phases.agreement(labels[valid], (bsd[valid] > cut).astype(int)), 4),
                                                  "kappa_in_afm_field": round(phases.kappa(labels[valid], (bsd[valid] > cut).astype(int)), 4),
                                                  "fraction_above_in_afm_field": round(float((bsd[valid] > cut).mean()), 4),
                                                  "fraction_above_whole_sem_field": round(float((bsd > cut)[np.isfinite(ch["bsd_sum"])].mean()), 4)}
    if "eds_c" in ch:  # what the EDS cube can do here
        eds = ["eds_c", "eds_o", "eds_al"]
        valid_e = valid & np.all([np.isfinite(ch[n]) for n in eds], axis=0)
        lab_e, _, _ = phases.kmeans(np.column_stack([phases.robust_scale(ch[n])[valid_e] for n in eds]), 2, seed=0)
        report["eds_windows_c_o_al"] = {"agreement_with_fire_classes": round(phases.agreement(lab_e, labels[valid_e]), 4),
                                        "kappa_with_fire_classes": round(phases.kappa(lab_e, labels[valid_e]), 4),
                                        "share_of_larger_fire_class": round(float(max(np.mean(labels[valid_e] == j) for j in range(2))), 4)}
    np.savez_compressed(out_dir / f"{name}.npz", classes=np.where(valid, labels, np.nan).astype(np.float32), bsd_sum_above_threshold=(bsd > cut).astype(np.float32))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--stacks", type=Path, default=Path("data/derived/stacks"))
    parser.add_argument("--phases", type=Path, default=Path("data/derived/phases"))
    parser.add_argument("--out", type=Path, default=Path("outputs/classify_phases.json"))
    args = parser.parse_args()
    args.phases.mkdir(parents=True, exist_ok=True)
    result = {"brass": brass(args.raw, args.stacks, args.phases), "wire60": wire(args.stacks, args.phases),
              "polymer_fine": polymer("polymer_fine", args.stacks, args.phases), "polymer_broad": polymer("polymer_broad", args.stacks, args.phases)}
    result["provenance"] = provenance.collect({"script": "scripts/classify_phases.py", "seeds": list(SEEDS)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
