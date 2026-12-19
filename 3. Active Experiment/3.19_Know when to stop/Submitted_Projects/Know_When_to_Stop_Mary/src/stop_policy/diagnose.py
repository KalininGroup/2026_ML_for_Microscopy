"""Mask-level error analysis (diagnosis only; not part of the decision policy).

Uses the original 7-class masks in data/raw/Masks to say WHAT the wrong
pixels really are (e.g. retained austenite counted as carbide).
"""

import numpy as np

from . import config as C
from .predict import ensemble_mask

PALETTE = {(0, 0, 255): "Austenite", (0, 255, 255): "FreshMartensite", (255, 0, 255): "EutecticCarbide",
           (135, 100, 65): "TempMart+SecCarb", (0, 255, 0): "SecondaryCarbides",
           (255, 255, 0): "TempMartensite", (247, 148, 29): "RetainedAustenite"}

CASES = [("Q980_0h_WC_Overview_Nital", "bse_low", "CONFIDENT ERROR (overestimate)"),
         ("AsCast_Detail_Vilella", "bse_low", "CONFIDENT ERROR (underestimate)"),
         ("AsCast_Detail_Nital", "bse_low", "UNCERTAIN but close"),
         ("Q980_9h_AC_Detail_Vilella", "bse_low", "SUCCESS")]


def class_map(region, raw_dir=C.ROOT / "data" / "raw" / "Masks"):
    """Per-pixel class names for the cropped region (needs data/raw from the download script)."""
    from PIL import Image

    t, l, h, w = region["crop_yxhw"]
    fid = region["views"]["bse_low"]["file_id"]
    rgb = np.asarray(Image.open(raw_dir / f"{fid}_Mask.png").convert("RGB"))[t:t + h, l:l + w]
    names = np.full(rgb.shape[:2], "?", dtype=object)
    for c, n in PALETTE.items():
        names[np.all(rgb == c, axis=-1)] = n
    return names


def mask_metrics(pred, truth):
    tp = (pred & truth).sum(); fp = (pred & ~truth).sum(); fn = (~pred & truth).sum()
    return dict(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                iou=tp / max(tp + fp + fn, 1), dice=2 * tp / max(2 * tp + fp + fn, 1))


def print_mask_metrics(dataset, ensembles, device, modality="BSE"):
    print(f"{'region':30s} {'view':9s} {'true%':>6s} {'pred%':>6s} {'prec':>5s} {'recall':>6s} {'IoU':>5s} {'Dice':>5s}")
    for held_out, _, test in dataset.folds():
        for r in test:
            truth = dataset.label(r["roi"])
            for v in C.MODALITIES[modality]:
                pred, _ = ensemble_mask(ensembles[(modality, held_out)], dataset.image(r["roi"], v), device)
                m = mask_metrics(pred, truth)
                print(f"{r['roi']:30s} {v:9s} {truth.mean() * 100:6.1f} {pred.mean() * 100:6.1f} {m['precision']:5.2f}"
                      f" {m['recall']:6.2f} {m['iou']:5.2f} {m['dice']:5.2f}")


def show_cases(dataset, ensembles, device, cases=CASES, modality="BSE", out_dir=None):
    import matplotlib.pyplot as plt

    region_of = {r["roi"]: r for r in dataset.regions}
    for roi, v, label in cases:
        r = region_of[roi]
        img, truth = dataset.image(roi, v), dataset.label(roi)
        pred, prob = ensemble_mask(ensembles[(modality, r["specimen"])], img, device)
        err = np.zeros(truth.shape + (3,))
        err[pred & truth] = [1, 1, 1]; err[pred & ~truth] = [1, 0, 0]; err[~pred & truth] = [0, 0.4, 1]
        fig, ax = plt.subplots(1, 5, figsize=(20, 4))
        for a, im, t in zip(ax, [img, truth, pred, prob, err],
                            ["image", "TRUE mask", "PREDICTED mask", "probability", "errors: red=extra, blue=missed"]):
            a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(t); a.axis("off")
        fig.suptitle(f"{roi} / {v}: {label} | true {truth.mean() * 100:.1f}% vs pred {pred.mean() * 100:.1f}%")
        if out_dir:
            fig.savefig(f"{out_dir}/case_{roi}_{v}.png", dpi=120, bbox_inches="tight")
        plt.show()
        try:
            names = class_map(r)
        except FileNotFoundError:
            print("  (data/raw/Masks not found: skipping the class breakdown)")
            continue
        for kind, sel in [("EXTRA (false positive)", pred & ~truth), ("MISSED (false negative)", ~pred & truth)]:
            if sel.sum() == 0:
                continue
            vals, counts = np.unique(names[sel], return_counts=True)
            share = ", ".join(f"{n} {c / sel.sum():.0%}" for n, c in sorted(zip(vals, counts), key=lambda x: -x[1]))
            print(f"  {kind}: {sel.mean() * 100:.1f}% of image -> really: {share}")


def _error_rgb(pred, truth):
    err = np.zeros(truth.shape + (3,))
    err[pred & truth] = [1, 1, 1]; err[pred & ~truth] = [1, 0, 0]; err[~pred & truth] = [0, 0.4, 1]
    return err


def show_trace_examples(dataset, ensembles, device, examples, kinds=("se_low_helped", "caught_error", "confident_wrong"),
                        per_kind=1, out_dir=None):
    """Figures for report examples picked by policy.pick_examples (worst case of each kind first).

    Row: bse_low image, se_low image, true mask, bse_low errors, se_low errors
    (red = extra carbide, blue = missed carbide).
    """
    import matplotlib.pyplot as plt

    region_of = {r["roi"]: r for r in dataset.regions}
    sort_key = {"se_low_helped": lambda t: t["err_bse_low_pp"] - t["error_pp"],
                "caught_error": lambda t: t["err_bse_low_pp"],
                "confident_wrong": lambda t: t["error_pp"]}
    for kind in kinds:
        chosen = sorted(examples.get(kind, []), key=sort_key.get(kind, lambda t: t["error_pp"]), reverse=True)[:per_kind]
        for t in chosen:
            r = region_of[t["roi"]]
            truth = dataset.label(r["roi"])
            img_b, img_s = dataset.image(r["roi"], C.FIRST_VIEW), dataset.image(r["roi"], C.SECOND_VIEW)
            m_b, _ = ensemble_mask(ensembles[("BSE", r["specimen"])], img_b, device)
            m_s, _ = ensemble_mask(ensembles[("SE", r["specimen"])], img_s, device)
            fig, ax = plt.subplots(1, 5, figsize=(20, 4))
            panels = [(img_b, f"{C.FIRST_VIEW} image"), (img_s, f"{C.SECOND_VIEW} image"), (truth, "TRUE mask"),
                      (_error_rgb(m_b, truth), f"{C.FIRST_VIEW} errors ({t['bse_low_pct']:.1f}%)"),
                      (_error_rgb(m_s, truth), f"{C.SECOND_VIEW} errors ({t['se_low_pct']:.1f}%)")]
            for a, (im, title) in zip(ax, panels):
                a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(title); a.axis("off")
            fig.suptitle(f"{kind}: {t['roi']} | true {t['true_pct']:.1f}% | answer {t['answer_pct']:.1f}% "
                         f"(err {t['error_pp']:.1f} pp) | disagreement {t['disagree_pp']:.1f} pp -> {t['decision']}")
            plt.tight_layout()
            if out_dir:
                fig.savefig(f"{out_dir}/example_{kind}_{t['roi']}.png", dpi=120, bbox_inches="tight")
            plt.show()
