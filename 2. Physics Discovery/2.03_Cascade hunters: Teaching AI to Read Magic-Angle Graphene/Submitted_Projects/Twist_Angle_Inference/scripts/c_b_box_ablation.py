"""Task 3 (J1) B-box feature ablation with unified contiguous same-E controls.

Reads Joel's raw (gate_V, bias_mV) feature boxes from `b/features @ e9e46ba`
(`docs/b_ablation_boxes.csv`, 77 boxes across 5 STM panels), maps them onto
C's canonical (E_grid, nu_grid) using C's +-40 mV pinned AxisFit
(`docs/c_real_matches_40mV.csv`), masks the union of each feature class per
(panel, cleaning), and compares against:
  1. Main control (`control_same_E`): N draws of the exact same pixel count
     taken as contiguous whole-column segments from a random start column in
     the feature's canonical E rows, using the same exclusion rule for all
     three features (outside all B boxes, falling back to non-feature pixels
     outside all B boxes when strict non-B columns are smaller than n_feat).
  2. Secondary control (`control_2d_E_shift`): N non-overlapping 2D
     placements of the feature patch shapes inside the valid +-40 mV domain
     avoiding all B boxes (side note only on low-E vs high-E mismatch).

Pre-merge reproduction (boxes on `b/features @ e9e46ba`):
    git show e9e46ba:docs/b_ablation_boxes.csv > /tmp/b_ablation_boxes_e9e46ba.csv
    ./.venv/bin/python scripts/c_b_box_ablation.py \
        --boxes /tmp/b_ablation_boxes_e9e46ba.csv \
        --matches docs/c_real_matches_40mV.csv \
        --out docs/c_b_box_ablation.csv

Post-merge reproduction (once `b/features` lands on `main`):
    ./.venv/bin/python scripts/c_b_box_ablation.py \
        --boxes docs/b_ablation_boxes.csv \
        --matches docs/c_real_matches_40mV.csv \
        --out docs/c_b_box_ablation.csv
"""
import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import cascade_hunters as ch
import numpy as np

from ch_team.inference import CascadeMatcher, NoFitError, canonical_grid
from ch_team.interfaces import AxisFit

ROOT = Path(__file__).resolve().parents[1]

CSV_FIELDS = (
    "panel",
    "arm",
    "mask",
    "status",
    "kept_frac",
    "theta",
    "eps",
    "w0w1",
    "cascade",
    "delta_theta",
    "delta_eps",
    "delta_w0w1",
    "top1_flip",
    "r_star",
    "at_bound",
    "v_cnp",
    "dv_per_nu",
    "c_nl",
    "de0",
    "gamma_tip",
    "cleaning",
    "mask_type",
    "tier",
    "delta_r_star",
    "n_feat",
    "pool_size",
    "pool_ratio",
    "pool_note",
    "control_pool",
)


def _blind_pe_and_axes(match_row):
    ds, pan = match_row["dataset"], match_row["panel"]
    exp = ch.load_experiment(ds, pan)
    cal = dict(exp["panel_meta"]["gate_to_filling"])
    pe = dict(
        bias=exp["bias"],
        gate=exp["gate"],
        didv=exp["didv"],
        panel_meta={"gate_to_filling": cal},
    )
    dv_nom = float(cal["V_per_nu"])
    pin_kw = dict(dv_rel_tol=0.01, vcnp_tol=0.05 * dv_nom)
    ax = AxisFit(
        v_cnp=float(match_row["v_cnp"]),
        dv_per_nu=float(match_row["dv_per_nu"]),
        c_nl=float(match_row["c_nl"]),
        de0=float(match_row["de0"]),
        gamma_tip=float(match_row["gamma_tip"]),
    )
    return exp, pe, pin_kw, ax


def _forward_in_data(exp, ax, E_grid, nu_grid, mask_40):
    gate = np.sort(np.asarray(exp["gate"], float))
    bias = np.sort(np.asarray(exp["bias"], float))
    Vg = ax.v_cnp + nu_grid * ax.dv_per_nu + ax.c_nl * (nu_grid ** 2)
    Vb = E_grid[:, None] + ax.de0 + ax.gamma_tip * nu_grid[None, :]
    in_data = (
        mask_40
        & ((Vg >= gate[0] - 1e-9) & (Vg <= gate[-1] + 1e-9))[None, :]
        & (Vb >= bias[0] - 1e-9)
        & (Vb <= bias[-1] + 1e-9)
    )
    return Vg, Vb, in_data


def _box_to_mask(box_row, Vg, Vb, in_data):
    g0, g1 = float(box_row["gate_min_V"]), float(box_row["gate_max_V"])
    b0, b1 = float(box_row["bias_min_mV"]), float(box_row["bias_max_mV"])
    return ((Vg >= g0) & (Vg <= g1))[None, :] & (Vb >= b0) & (Vb <= b1) & in_data


def _sample_same_e_contiguous_controls(feat_mask, all_b_mask, in_data, n_controls, seed):
    """Draw N contiguous whole-column-segment controls from a random start column in `pool`."""
    n_feat = int(feat_mask.sum())
    feat_E_rows = feat_mask.any(axis=1)[:, None]
    feat_cols = feat_mask.any(axis=0)
    all_b_cols = all_b_mask.any(axis=0)

    pool_cols = in_data & feat_E_rows & (~all_b_cols)[None, :]
    pool_pix = in_data & feat_E_rows & (~feat_cols)[None, :] & (~all_b_mask)
    pool_nonfeat = in_data & feat_E_rows & (~feat_cols)[None, :]

    if int(pool_cols.sum()) >= n_feat:
        pool = pool_cols
        pool_kind = "outside_all_B_cols"
    elif int(pool_pix.sum()) >= n_feat:
        pool = pool_pix
        pool_kind = "outside_all_B_pix_fallback"
    elif int(pool_nonfeat.sum()) >= n_feat:
        pool = pool_nonfeat
        pool_kind = "nonfeat_cols_fallback"
    else:
        raise RuntimeError(
            f"same-E non-feature pool ({int(pool_nonfeat.sum())}) smaller than feature ({n_feat})"
        )

    pcols = np.where(pool.any(axis=0))[0]
    rng = np.random.default_rng(seed)
    starts = rng.choice(len(pcols), size=n_controls, replace=(len(pcols) < n_controls))

    masks = []
    for s in starts:
        s = int(s)
        col_seq = list(pcols[s:]) + list(pcols[:s])
        m = np.zeros(pool.shape, dtype=bool)
        rem = n_feat
        for c in col_seq:
            if rem == 0:
                break
            col_rows = np.where(pool[:, int(c)])[0]
            if len(col_rows) <= rem:
                m[col_rows, int(c)] = True
                rem -= len(col_rows)
            else:
                lo = (len(col_rows) - rem) // 2
                m[col_rows[lo : lo + rem], int(c)] = True
                rem = 0
                break
        assert int(m.sum()) == n_feat and not (m & ~pool).any()
        masks.append(m)

    return masks, pool_kind, int(pool.sum())


def _sample_2d_controls(box_masks, feat_mask, forbidden_mask, in_data, n_controls, seed, allow_missing=False):
    shapes = []
    for bm in box_masks:
        if not bm.any():
            continue
        rs = np.where(bm.any(axis=1))[0]
        cs = np.where(bm.any(axis=0))[0]
        shapes.append((bm[rs[0] : rs[-1] + 1, cs[0] : cs[-1] + 1], int(bm.sum())))
    shapes.sort(key=lambda x: x[1], reverse=True)

    def _draw_from(forbid_mask):
        allowed = in_data & ~forbid_mask
        out = []
        for trial in range(n_controls * 80):
            if len(out) >= n_controls:
                break
            rng = np.random.default_rng(seed + trial)
            placed = np.zeros(feat_mask.shape, dtype=bool)
            ok = True
            for patch, _ in shapes:
                h, w = patch.shape
                cands = []
                for r in range(feat_mask.shape[0] - h + 1):
                    for c in range(feat_mask.shape[1] - w + 1):
                        sub = allowed[r : r + h, c : c + w] & ~placed[r : r + h, c : c + w]
                        if np.all(sub[patch]):
                            cands.append((r, c))
                if not cands:
                    ok = False
                    break
                r, c = cands[int(rng.integers(len(cands)))]
                placed[r : r + h, c : c + w] |= patch
            if ok:
                out.append(placed)
        return out

    masks = _draw_from(forbidden_mask)
    if len(masks) == n_controls:
        return masks, "all_b"
    masks = _draw_from(feat_mask)
    if len(masks) == n_controls:
        return masks, "feat_only_fallback"
    if allow_missing:
        return None, "no_2d_fit"
    raise RuntimeError(f"only placed {len(masks)}/{n_controls} 2D shifted controls")


def _format_row(
    pid, cleaning, mask_name, mask_type, tier, control_pool,
    n_feat, pool_size, pool_ratio, pool_note, base_pred, base_r, ax, res,
):
    if res is None:
        return {
            "panel": pid,
            "arm": "fixed",
            "mask": mask_name,
            "status": "no_fit",
            "kept_frac": "",
            "theta": "",
            "eps": "",
            "w0w1": "",
            "cascade": "",
            "delta_theta": "",
            "delta_eps": "",
            "delta_w0w1": "",
            "top1_flip": "",
            "r_star": "",
            "at_bound": "",
            "v_cnp": f"{ax.v_cnp:.4f}",
            "dv_per_nu": f"{ax.dv_per_nu:.4f}",
            "c_nl": f"{ax.c_nl:.5f}",
            "de0": f"{ax.de0:.4f}",
            "gamma_tip": f"{ax.gamma_tip:.4f}",
            "cleaning": cleaning,
            "mask_type": mask_type,
            "tier": tier,
            "delta_r_star": "",
            "n_feat": str(n_feat),
            "pool_size": str(pool_size),
            "pool_ratio": pool_ratio,
            "pool_note": pool_note,
            "control_pool": control_pool,
        }
    pred, diag = res
    at_b = ";".join(diag["at_bound"]) if diag["at_bound"] else "none"
    return {
        "panel": pid,
        "arm": "fixed",
        "mask": mask_name,
        "status": "ok",
        "kept_frac": f"{diag['kept_frac']:.4f}",
        "theta": f"{pred.theta:.2f}",
        "eps": f"{pred.eps:.0f}",
        "w0w1": f"{pred.w0w1:.1f}",
        "cascade": pred.cascade,
        "delta_theta": f"{pred.theta - base_pred.theta:+.2f}",
        "delta_eps": f"{pred.eps - base_pred.eps:+.0f}",
        "delta_w0w1": f"{pred.w0w1 - base_pred.w0w1:+.1f}",
        "top1_flip": str(int(pred.cascade != base_pred.cascade)),
        "r_star": f"{diag['r_star']:.4f}",
        "at_bound": at_b,
        "v_cnp": f"{ax.v_cnp:.4f}",
        "dv_per_nu": f"{ax.dv_per_nu:.4f}",
        "c_nl": f"{ax.c_nl:.5f}",
        "de0": f"{ax.de0:.4f}",
        "gamma_tip": f"{ax.gamma_tip:.4f}",
        "cleaning": cleaning,
        "mask_type": mask_type,
        "tier": tier,
        "delta_r_star": f"{diag['r_star'] - base_r:+.4f}",
        "n_feat": str(n_feat),
        "pool_size": str(pool_size),
        "pool_ratio": pool_ratio,
        "pool_note": pool_note,
        "control_pool": control_pool,
    }


def _eval_mask(matcher, pe, pin_kw, ax, pixel_mask):
    try:
        pred, _, diag = matcher.infer_diagnostics(pe, **pin_kw, pixel_mask=pixel_mask, fixed_axes=ax)
        return pred, diag
    except NoFitError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", default=str(ROOT / "docs" / "b_ablation_boxes.csv"))
    ap.add_argument("--matches", default=str(ROOT / "docs" / "c_real_matches_40mV.csv"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "c_b_box_ablation.csv"))
    ap.add_argument(
        "--features",
        nargs="+",
        default=["window", "reset", "far_branch"],
        choices=["window", "reset", "far_branch"],
    )
    ap.add_argument("--n-controls", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7200)
    args = ap.parse_args()

    with open(args.boxes, newline="") as f:
        boxes = list(csv.DictReader(f))
    with open(args.matches, newline="") as f:
        matches = {(r["dataset"], r["panel"]): r for r in csv.DictReader(f) if r["dataset"] != "zhang2026"}

    E_grid, nu_grid = canonical_grid()
    n_E, n_nu = len(E_grid), len(nu_grid)
    mask_40 = np.broadcast_to((np.abs(E_grid) <= 40.0)[:, None], (n_E, n_nu)).copy()

    matcher = CascadeMatcher()

    groups = []
    seen_groups = set()
    for b in boxes:
        key = (b["dataset"], b["panel"], b["cleaning"])
        if (b["dataset"], b["panel"]) not in matches or key in seen_groups:
            continue
        seen_groups.add(key)
        groups.append(key)

    rows = []
    summary_lines = []
    for g_idx, (ds, pan, cl) in enumerate(groups):
        pid = f"{ds}/{pan}"
        m_row = matches[(ds, pan)]
        exp, pe, pin_kw, ax = _blind_pe_and_axes(m_row)
        Vg, Vb, in_data = _forward_in_data(exp, ax, E_grid, nu_grid, mask_40)

        base_res = _eval_mask(matcher, pe, pin_kw, ax, mask_40)
        if base_res is None:
            raise RuntimeError(f"baseline 40 mV fit failed for {pid}")
        base_pred, base_diag = base_res
        base_r = base_diag["r_star"]
        rows.append(
            _format_row(
                pid, cl, "full_40mV", "baseline", "baseline", "n/a",
                0, "n/a", "n/a", "", base_pred, base_r, ax, base_res,
            )
        )

        g_boxes = [b for b in boxes if (b["dataset"], b["panel"], b["cleaning"]) == (ds, pan, cl)]
        all_b_mask = np.logical_or.reduce([_box_to_mask(b, Vg, Vb, in_data) for b in g_boxes])

        for f_idx, feat in enumerate(args.features):
            f_boxes = [b for b in g_boxes if b["feature"] == feat]
            if not f_boxes:
                continue
            box_masks = [_box_to_mask(b, Vg, Vb, in_data) for b in f_boxes]
            feat_mask = np.logical_or.reduce(box_masks)
            n_feat = int(feat_mask.sum())
            if n_feat == 0:
                continue

            tier = "primary" if feat == "window" else "exploratory"
            feat_res = _eval_mask(matcher, pe, pin_kw, ax, mask_40 & ~feat_mask)
            if feat_res is None:
                raise RuntimeError(f"NoFitError on feature {feat} for {pid} ({cl})")
            rows.append(
                _format_row(
                    pid, cl, f"hide_{feat}", "feature", tier, "n/a",
                    n_feat, "n/a", "n/a", "", base_pred, base_r, ax, feat_res,
                )
            )

            ctrl_seed = args.seed + g_idx * 100 + f_idx * 20
            same_e_masks, ctrl_pool_kind, pool_sz = _sample_same_e_contiguous_controls(
                feat_mask, all_b_mask, in_data, args.n_controls, ctrl_seed
            )
            ctrl_pool = f"{ctrl_pool_kind}({pool_sz})"
            ratio = pool_sz / n_feat
            pool_ratio_str = f"{ratio:.2f}"
            pool_note = "controls overlap, spread is not an error bar." if pool_sz < 2 * n_feat else ""

            same_e_res = []
            for k, cm in enumerate(same_e_masks):
                res = _eval_mask(matcher, pe, pin_kw, ax, mask_40 & ~cm)
                if res is None:
                    raise RuntimeError(f"NoFitError on same-E control {k} for {pid} ({cl}, {feat})")
                same_e_res.append(res)
                rows.append(
                    _format_row(
                        pid, cl, f"ctrl_same_E_{feat}_{k}", "control_same_E", tier, ctrl_pool,
                        n_feat, pool_sz, pool_ratio_str, pool_note, base_pred, base_r, ax, res,
                    )
                )

            d2_masks, d2_note = _sample_2d_controls(
                box_masks, feat_mask, all_b_mask, in_data, args.n_controls,
                args.seed + 10000 + g_idx * 100 + f_idx * 20,
                allow_missing=(feat != "window"),
            )
            d2_res = []
            if d2_masks is not None:
                for k, cm in enumerate(d2_masks):
                    res = _eval_mask(matcher, pe, pin_kw, ax, mask_40 & ~cm)
                    if res is None:
                        raise RuntimeError(f"NoFitError on 2D control {k} for {pid} ({cl}, {feat})")
                    d2_res.append(res)
                    rows.append(
                        _format_row(
                            pid, cl, f"ctrl_2d_{feat}_{k}", "control_2d_E_shift", tier, d2_note,
                            n_feat, "n/a", "n/a", "", base_pred, base_r, ax, res,
                        )
                    )

            f_dr = feat_res[1]["r_star"] - base_r
            f_flip = int(feat_res[0].cascade != base_pred.cascade)
            se_drs = np.array([r[1]["r_star"] - base_r for r in same_e_res])
            se_flips = sum(int(r[0].cascade != base_pred.cascade) for r in same_e_res)
            overlap_str = f" [{pool_note}]" if pool_note else ""
            if d2_res:
                d2_drs = np.array([r[1]["r_star"] - base_r for r in d2_res])
                d2_flips = sum(int(r[0].cascade != base_pred.cascade) for r in d2_res)
                d2_str = f"2d_sec d_r*={d2_drs.mean():+.4f}+-{d2_drs.std():.4f} flips={d2_flips}/{args.n_controls} ({d2_note})"
            else:
                d2_str = f"2d_sec {d2_note}"

            summary_lines.append(
                f"[{tier:11s}] {pid:22s} | {cl:17s} | {feat:10s} | pix {n_feat:4d}/{int(in_data.sum()):4d} ({100*n_feat/in_data.sum():4.1f}%) "
                f"| base r*={base_r:.4f} ({base_pred.theta:.2f},{base_pred.eps:.0f},{base_pred.w0w1:.1f}) "
                f"| hide r*={feat_res[1]['r_star']:.4f} d_r*={f_dr:+.4f} -> ({feat_res[0].theta:.2f},{feat_res[0].eps:.0f},{feat_res[0].w0w1:.1f}) flip={f_flip} "
                f"| sameE_blk d_r*={se_drs.mean():+.4f}+-{se_drs.std():.4f} [{se_drs.min():+.4f}..{se_drs.max():+.4f}] flips={se_flips}/{args.n_controls} pool={pool_sz}/{n_feat} ratio={pool_ratio_str}{overlap_str} ({ctrl_pool_kind}) "
                f"| {d2_str}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {out_path} ({len(rows)} rows)")
    for line in summary_lines:
        print(line)


if __name__ == "__main__":
    main()
