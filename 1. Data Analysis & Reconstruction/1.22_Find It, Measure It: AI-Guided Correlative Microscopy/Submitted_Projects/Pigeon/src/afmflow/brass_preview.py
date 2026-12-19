"""Brass integration preview: candidate association and visualization, not registration validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def match_candidates(afm, eds, step, offset_um):
    """Match only unique one-to-one associations in BOTH registration variants."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Invalid EDS pixel spacing")
    ox, oy = map(float, offset_um)
    if not np.isfinite([ox, oy]).all():
        raise ValueError("Invalid offset")
    if not afm["rank"].is_unique or not eds["priority"].is_unique:
        raise ValueError("Candidate IDs must be unique")
    if not np.isfinite(afm[["x_sem_um", "y_sem_um"]].to_numpy(float)).all():
        raise ValueError("Nonfinite AFM candidate coordinates")
    if not np.isfinite(eds[["x_stage_sem_frame", "y_stage_sem_frame", "radius_pixels"]].to_numpy(float)).all() or (eds.radius_pixels <= 0).any():
        raise ValueError("Invalid EDS candidate geometry")
    rows = {}
    for _, r in afm.iterrows():
        key = f"AFM_{int(r['rank'])}"
        rows[key] = dict(candidate_id=key, source=r["source"], afm_source=r["source"],
                         x_sem_um_assumed=r["x_sem_um"], y_sem_um_assumed=r["y_sem_um"],
                         conclusion=r["conclusion"], afm_recommendation=r["next_measurement"],
                         afm_pipeline_confidence=r["confidence"], supporting_channels=r["supporting_channels"],
                         afm_evidence=r["evidence"], match_status="AFM pipeline candidate")
    afm_anchor = afm.source.eq("AFM").to_numpy()
    associations = []
    for _, r in eds.sort_values("priority").iterrows():
        x, y = float(r.x_stage_sem_frame), float(r.y_stage_sem_frame)
        radius = float(r.radius_pixels) * step
        d0 = np.hypot(afm.x_sem_um-x, afm.y_sem_um-y)
        d1 = np.hypot(afm.x_sem_um+ox*afm_anchor-x, afm.y_sem_um+oy*afm_anchor-y)
        m0 = afm.loc[d0 <= radius, "rank"].astype(int).tolist()
        m1 = afm.loc[d1 <= radius, "rank"].astype(int).tolist()
        proposed = m0[0] if len(m0) == 1 and m0 == m1 else None
        associations.append((r, x, y, radius, d0, d1, m0, m1, proposed))
    # A match must also be exclusive across EDS recommendations.
    targets = [a[-1] for a in associations if a[-1] is not None]
    audit = []
    for r, x, y, radius, d0, d1, m0, m1, proposed in associations:
        p = int(r.priority)
        if proposed is not None and targets.count(proposed) == 1:
            key = f"AFM_{proposed}"
            rows[key]["source"] += " + EDS"
            rows[key]["match_status"] = "Match under both variants"
        else:
            key = f"EDS_{p}"
            status = "Possible registration-dependent overlap" if m0 or m1 else "No match within radius"
            rows[key] = dict(candidate_id=key, source="EDS", x_sem_um_assumed=x,
                             y_sem_um_assumed=y, conclusion="Unresolved", match_status=status)
        rows[key].update(eds_priority=p, eds_x_sem_um_assumed=x, eds_y_sem_um_assumed=y,
                         eds_recommendation=r["recommended_measurement"], eds_score=r["score"],
                         eds_evidence=r["evidence"], preview_afm_pixels=r["preview_afm_pixels"],
                         preview_mean_afm_nm=1000*r["preview_mean_afm_um"],
                         saved_matches=json.dumps(m0), offset_matches=json.dumps(m1))
        audit.append(dict(eds_priority=p, saved_matches=json.dumps(m0), offset_matches=json.dumps(m1),
                          nearest_saved_um_assumed=float(d0.min()), nearest_offset_um_assumed=float(d1.min()),
                          radius_um_assumed=radius, candidate_id=key))
    table = pd.DataFrame(rows.values())
    table["registration_status"] = "PROVISIONAL"
    table["coordinate_unit_status"] = "Assumed um; EDS units unverified"
    return table, pd.DataFrame(audit)


def plot_decision_map(afm, eds_plan, eds, afm_grid, reg, se, output, record_count):
    """Preserve native sampling; blank AFM cells are marked as unavailable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    def extent(x0, y0, dx, dy, nx, ny):
        return [x0-dx/2, x0+(nx-.5)*dx, y0-dy/2, y0+(ny-.5)*dy]
    xs, ys = eds["x_stage_sem_frame"], eds["y_stage_sem_frame"]
    dx, dy = xs[1]-xs[0], ys[1]-ys[0]
    sem_extent = extent(**{k: reg[k] for k in ("x0","y0","dx","dy","nx","ny")})
    eds_extent = extent(xs[0], ys[0], dx, dy, len(xs), len(ys))
    if se.shape != (reg["ny"], reg["nx"]):
        raise ValueError("SEM array shape does not match registered reference grid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout="constrained")
    lo, hi = np.nanpercentile(se, [2,98])
    axes[0].imshow(se, cmap="gray", extent=sem_extent, origin="lower", vmin=lo, vmax=hi)
    axes[0].set_title("SEM | saved candidate positions")
    axes[1].imshow(eds["total_signal"], cmap="gray", extent=eds_extent, origin="lower")
    axes[1].set_title("EDS | total signal and priorities")
    h = np.where(afm_grid["valid"], afm_grid["height"]*1000, np.nan)
    limit = max(float(np.nanmax(np.abs(h))), 1e-6)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e3e3e3")
    im = axes[2].imshow(h, cmap=cmap, extent=eds_extent, origin="lower", vmin=-limit, vmax=limit)
    axes[2].set_title("AFM | proposed offset (grey = unavailable)")
    fig.colorbar(im, ax=axes[2], label="Relative AFM height (nm)", shrink=.72)
    colors = {"shape":"limegreen","composition":"orange","mixed":"deepskyblue",
              "flat or hidden":"white","not enough data":"gray","outside SEM BSD field":"violet"}
    handles = []
    for label, group in afm.groupby("conclusion"):
        c = colors.get(label,"gray")
        for ax in axes[:2]:
            ax.scatter(group.x_sem_um,group.y_sem_um,c=c,s=27,edgecolors="black",linewidths=.5)
        handles.append(Line2D([0],[0],marker="o",linestyle="None",markerfacecolor=c,
                              markeredgecolor="black",label=label))
    for _, r in eds_plan.iterrows():
        x,y = r.x_stage_sem_frame,r.y_stage_sem_frame
        for ax in axes:
            ax.add_patch(plt.Circle((x,y),r.radius_pixels*abs(dx),fill=False,color="magenta",lw=1.6))
            ax.text(x+r.radius_pixels*abs(dx),y,f"E{int(r.priority)}",color="white",fontsize=8,
                    clip_on=True,bbox=dict(facecolor="purple",alpha=.85,pad=1.5))
    handles.append(Line2D([0],[0],color="magenta",label="EDS recommendation ROI"))
    for ax,bounds in zip(axes,[sem_extent,eds_extent,eds_extent]):
        ax.set_xlim(bounds[:2]); ax.set_ylim(bounds[2:]); ax.set_aspect("equal")
        ax.set_xlabel("Stage x (µm assumed)"); ax.set_ylabel("Stage y (µm assumed)")
    fig.legend(handles=handles,loc="outside lower center",ncol=4,fontsize=8)
    fig.suptitle(f"Team Pigeon — Brass correlative decision map\n"
                 f"PROVISIONAL registration | {record_count} candidate records",fontweight="bold")
    fig.savefig(output,dpi=240)
    plt.close(fig)
