"""Literature-informed characterisation of the discovered phenotypes.

Published single-virus tracking studies describe a richer vocabulary of motion
than the four elementary DC-MSS states.  This module matches each discovered
phenotype against that vocabulary -- as an *interpretative reference*, never
as ground truth.  Nothing is forced: a phenotype may match several reference
behaviours, or none at all, and a phenotype matching none is kept and marked,
because it may be a pattern worth investigating rather than an error.

Two separations are maintained throughout.

1. **Physical measurement versus biological mechanism.**  Every statement here
   is about what the trajectories do.  Confinement is not evidence of receptor
   binding, immobilisation is not evidence of successful entry, directed
   motion is not evidence of motor-mediated transport, and disappearance is
   not evidence of internalisation.

2. **Supported versus unsupported naming.**  For every reference behaviour the
   module records which saved measurements support the call, and which
   measurements that would be needed are not available.  A behaviour whose
   decisive measurement does not exist is reported as *not assessable*, not as
   absent.

Reference reading (interpretative context, not a source of labels):
Conca et al. 2025 (PMID 39976108); Christie et al. 2022 (PMID 36490345);
Lin et al. 2026 (DOI 10.64898/2026.04.03.716319, preprint); Milewska et al.
2018 (PMID 29142129); PMID 36016458; Ewers et al. 2005 (PMID 16219700);
Schelhaas et al. 2008 (PMID 18773072); Helmuth et al. 2007 (PMID 17532228);
DeepSPT 2025 (DOI 10.1038/s41592-025-02665-8).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

#: Descriptors this project does not currently compute, named once so that the
#: same wording is used everywhere a gap is reported.
NOT_COMPUTED = {
    "confinement_centre_drift":
        "displacement of the centre of a confined segment over time "
        "(needed to separate drifting confinement from static confinement)",
    "confinement_radius":
        "MSD-plateau confinement radius per confined segment, as distinct "
        "from the whole-trajectory radius of gyration",
    "segment_direction_angles":
        "per-segment heading and the angle between consecutive headings "
        "(needed to call directional reversals from geometry rather than "
        "from state transitions)",
    "hop_displacement":
        "displacement accumulated between two successive immobile periods "
        "(needed to call hop-diffusion rather than generic intermittency)",
    "duty_cycle":
        "the ratio of moving to stationary time within a directed phase "
        "(needed for a quantitative stop-and-go call)",
    "anisotropy_axis_stability":
        "stability of the principal axis of displacement along the "
        "trajectory (needed to separate anisotropic linear diffusion from a "
        "trajectory that is merely elongated)",
}


def _g(r, name, default=np.nan):
    v = r.get(f"{name}__median", default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _cat(r, name):
    return str(r.get(f"{name}__mode", "") or "")


# Each rule returns (matched, evidence string).  `measurements` lists the
# saved quantities the rule reads; `gaps` lists quantities from NOT_COMPUTED
# that would make the call stronger or that currently prevent a confident one.
def _free_fast(r):
    d = _g(r, "free_D_gap_aware_time_weighted")
    f = _g(r, "time_frac_free", 0)
    a = _g(r, "alpha_nonnegative")
    ok = f >= 0.5 and np.isfinite(d) and d >= 1.0 and (not np.isfinite(a) or a >= 0.8)
    return ok, f"free occupancy {f:.2f}, free-state D {d:.2f} um^2/s, alpha {a:.2f}"


def _free_slow(r):
    d = _g(r, "free_D_gap_aware_time_weighted")
    f = _g(r, "time_frac_free", 0)
    a = _g(r, "alpha_nonnegative")
    ok = f >= 0.5 and np.isfinite(d) and d < 1.0
    return ok, f"free occupancy {f:.2f}, free-state D {d:.2f} um^2/s, alpha {a:.2f}"


def _conf_tight(r):
    c = _g(r, "time_frac_confined", 0)
    rg = _g(r, "radius_gyration_um")
    ok = c >= 0.5 and np.isfinite(rg) and rg < 0.35
    return ok, f"confined occupancy {c:.2f}, radius of gyration {rg:.3f} um"


def _conf_loose(r):
    c = _g(r, "time_frac_confined", 0)
    rg = _g(r, "radius_gyration_um")
    ok = c >= 0.5 and np.isfinite(rg) and rg >= 0.35
    return ok, f"confined occupancy {c:.2f}, radius of gyration {rg:.3f} um"


def _immobile_persistent(r):
    i = _g(r, "time_frac_immobile", 0)
    lr = _g(r, "longest_run_fraction", 0)
    dw = _g(r, "immobile_dwell_max_s")
    ok = i >= 0.8 and lr >= 0.7
    return ok, (f"immobile occupancy {i:.2f}, longest single run "
                f"{lr:.2f} of the trajectory, longest immobile dwell "
                f"{dw:.2f} s")


def _progressive_confinement(r):
    dc = _g(r, "half_change_frac_confined", 0)
    e, l = _g(r, "early_half_frac_confined"), _g(r, "late_half_frac_confined")
    dm = _g(r, "half_mobility_change_normalized", 0)
    ok = np.isfinite(dc) and dc >= 0.15 and (not np.isfinite(dm) or dm <= 0.05)
    return ok, (f"confined fraction rises from {e:.2f} (first half) to "
                f"{l:.2f} (second half); normalised mobility change {dm:+.3f}")


def _progressive_immobilisation(r):
    di = _g(r, "half_change_frac_immobile", 0)
    e, l = _g(r, "early_half_frac_immobile"), _g(r, "late_half_frac_immobile")
    fin = _cat(r, "final_state")
    ok = np.isfinite(di) and di >= 0.15 and fin == "immobile"
    return ok, (f"immobile fraction rises from {e:.2f} to {l:.2f}; "
                f"modal final state '{fin}'")


def _release_like(r):
    di = _g(r, "half_change_frac_immobile", 0)
    away = _g(r, "rate_away_immobile_per_s", 0)
    de, dl = _g(r, "D100_early"), _g(r, "D100_late")
    starts = _g(r, "starts_immobile", 0)
    ok = (np.isfinite(di) and di <= -0.15 and away > 0
          and (not (np.isfinite(de) and np.isfinite(dl)) or dl > de))
    return ok, (f"immobile fraction falls from {_g(r,'early_half_frac_immobile'):.2f} "
                f"to {_g(r,'late_half_frac_immobile'):.2f}; away-from-immobile "
                f"rate {away:.2f}/s; D100 {de:.3f} -> {dl:.3f}; "
                f"starts immobile in {starts:.2f} of members")


def _trap_release_repeated(r):
    runs = _g(r, "immobile_n_runs", 0)
    toward = _g(r, "n_toward_immobile", 0)
    away = _g(r, "n_away_immobile", 0)
    ok = runs >= 2 and toward >= 1 and away >= 1
    return ok, (f"{runs:.0f} separate immobile runs, {toward:.0f} entries into "
                f"and {away:.0f} exits from the immobile state")


def _intermittent(r):
    ir, fr = _g(r, "immobile_n_runs", 0), _g(r, "free_n_runs", 0)
    sw = _g(r, "switching_rate_per_s", 0)
    dw = _g(r, "dwell_median_s")
    ok = ir >= 2 and fr >= 2 and sw >= 0.5
    return ok, (f"{ir:.0f} immobile and {fr:.0f} free runs alternating, "
                f"switching rate {sw:.2f}/s, median dwell {dw:.2f} s")


def _drifting_confinement(r):
    # Not assessable: the decisive measurement is the displacement of the
    # centre of the confined segment, which this project does not compute.
    return False, "not assessable from the available descriptors"


def _anisotropic_linear(r):
    asym = _g(r, "asymmetry_wagner")
    a = _g(r, "alpha_nonnegative")
    dirf = _g(r, "time_frac_directed", 0)
    ok = (np.isfinite(asym) and asym >= 0.5 and np.isfinite(a)
          and 0.7 <= a <= 1.3 and dirf < 0.2)
    return ok, (f"Wagner asymmetry {asym:.2f} with alpha {a:.2f} and only "
                f"{dirf:.2f} directed occupancy")


def _directed_persistent(r):
    dirf = _g(r, "time_frac_directed", 0)
    ac = _g(r, "displacement_autocorr_normalized")
    dw = _g(r, "directed_dwell_max_s")
    ok = dirf >= 0.5 and (not np.isfinite(ac) or ac > 0)
    return ok, (f"directed occupancy {dirf:.2f}, displacement "
                f"autocorrelation {ac:+.3f}, longest directed dwell {dw:.2f} s")


def _stop_and_go(r):
    dr = _g(r, "directed_n_runs", 0)
    ir, cr = _g(r, "immobile_n_runs", 0), _g(r, "confined_n_runs", 0)
    ok = dr >= 2 and (ir + cr) >= 1
    return ok, (f"{dr:.0f} separate directed runs interleaved with "
                f"{ir:.0f} immobile and {cr:.0f} confined runs")


def _reversals(r):
    # A->B->A is a reversal of motion STATE.  It says nothing about whether the
    # particle reversed its direction of travel, which needs segment headings.
    n = _g(r, "n_immediate_reversals", 0)
    rate = _g(r, "rate_immediate_reversals_per_s", 0)
    ac = _g(r, "displacement_autocorr_normalized")
    ok = n >= 1 and rate > 0
    return ok, (f"{n:.0f} immediate state reversals ({rate:.2f}/s); "
                f"displacement autocorrelation {ac:+.3f}")


def _multiphase(r):
    nd = _g(r, "n_distinct_states", 0)
    nr = _g(r, "n_state_runs", 0)
    tci = _g(r, "trajectory_complexity_index")
    ok = nd >= 3 or nr >= 4
    return ok, (f"{nd:.0f} distinct states in {nr:.0f} runs, complexity "
                f"index {tci:.2f}")


REFERENCE_BEHAVIOURS = {
    "rapid_free_diffusion": dict(
        rule=_free_fast, label="rapid free diffusion",
        measurements=["time_frac_free", "free_D_gap_aware_time_weighted",
                      "alpha_nonnegative"],
        gaps=[]),
    "slow_free_diffusion": dict(
        rule=_free_slow, label="slow free diffusion",
        measurements=["time_frac_free", "free_D_gap_aware_time_weighted",
                      "alpha_nonnegative"],
        gaps=[]),
    "tight_confinement": dict(
        rule=_conf_tight, label="tight confinement",
        measurements=["time_frac_confined", "radius_gyration_um",
                      "confined_D_gap_aware_time_weighted"],
        gaps=["confinement_radius"]),
    "loose_confinement": dict(
        rule=_conf_loose, label="loose confinement",
        measurements=["time_frac_confined", "radius_gyration_um"],
        gaps=["confinement_radius"]),
    "persistent_immobilisation": dict(
        rule=_immobile_persistent, label="persistent immobilisation",
        measurements=["time_frac_immobile", "longest_run_fraction",
                      "immobile_dwell_max_s", "final_state"],
        gaps=[]),
    "progressive_confinement": dict(
        rule=_progressive_confinement, label="progressive confinement",
        measurements=["half_change_frac_confined", "early_half_frac_confined",
                      "late_half_frac_confined",
                      "half_mobility_change_normalized"],
        gaps=["confinement_radius"]),
    "progressive_immobilisation": dict(
        rule=_progressive_immobilisation, label="progressive immobilisation",
        measurements=["half_change_frac_immobile", "early_half_frac_immobile",
                      "late_half_frac_immobile", "final_state",
                      "time_to_first_immobile_s"],
        gaps=[]),
    "release_like_transition": dict(
        rule=_release_like, label="release-like mobility transition",
        measurements=["half_change_frac_immobile", "rate_away_immobile_per_s",
                      "D100_early", "D100_late", "starts_immobile"],
        gaps=[]),
    "repeated_trapping_and_release": dict(
        rule=_trap_release_repeated, label="repeated trapping and release",
        measurements=["immobile_n_runs", "n_toward_immobile",
                      "n_away_immobile", "immobile_dwell_median_s"],
        gaps=[]),
    "intermittent_or_hop_like": dict(
        rule=_intermittent, label="intermittent / hop-like motion",
        measurements=["immobile_n_runs", "free_n_runs",
                      "switching_rate_per_s", "dwell_median_s"],
        gaps=["hop_displacement"]),
    "drifting_confinement": dict(
        rule=_drifting_confinement, label="drifting confinement",
        measurements=[],
        gaps=["confinement_centre_drift", "confinement_radius"]),
    "anisotropic_linear_diffusion": dict(
        rule=_anisotropic_linear, label="anisotropic linear diffusion",
        measurements=["asymmetry_wagner", "alpha_nonnegative",
                      "time_frac_directed"],
        gaps=["anisotropy_axis_stability", "segment_direction_angles"]),
    "persistent_directed_motion": dict(
        rule=_directed_persistent, label="persistent directed motion",
        measurements=["time_frac_directed",
                      "displacement_autocorr_normalized",
                      "directed_dwell_max_s"],
        gaps=["segment_direction_angles"]),
    "stop_and_go_directional": dict(
        rule=_stop_and_go, label="stop-and-go directional motion",
        measurements=["directed_n_runs", "immobile_n_runs",
                      "confined_n_runs", "directed_dwell_median_s"],
        gaps=["duty_cycle", "segment_direction_angles"]),
    "directional_reversals": dict(
        rule=_reversals, label="state reversals (A-B-A; not geometric reversal)",
        measurements=["n_immediate_reversals",
                      "rate_immediate_reversals_per_s",
                      "displacement_autocorr_normalized"],
        gaps=["segment_direction_angles"]),
    "complex_multiphase": dict(
        rule=_multiphase, label="complex multiphase trajectory",
        measurements=["n_distinct_states", "n_state_runs",
                      "trajectory_complexity_index", "transition_entropy"],
        gaps=[]),
}

#: behaviours whose decisive measurement is simply not computed, so they can
#: never be called with the present descriptor set
NOT_ASSESSABLE = [k for k, v in REFERENCE_BEHAVIOURS.items()
                  if not v["measurements"]]

MECHANISM_CAUTION = (
    "These are physical descriptions of motion. Confinement is not evidence "
    "of receptor binding, immobilisation is not evidence of successful entry, "
    "directed motion is not evidence of motor-mediated transport, and the "
    "disappearance of a particle is not evidence of internalisation.")


def annotate(cat: pd.DataFrame) -> pd.DataFrame:
    """Add reference-behaviour matches and the evidence/gap columns."""
    rows = []
    for r in cat.to_dict("records"):
        matched, evid, meas, gaps, unavailable = [], [], set(), set(), []
        for key, spec in REFERENCE_BEHAVIOURS.items():
            present = [m for m in spec["measurements"]
                       if f"{m}__median" in r or f"{m}__mode" in r]
            if not spec["measurements"]:
                unavailable.append(key)
                gaps.update(spec["gaps"])
                continue
            if len(present) < max(1, len(spec["measurements"]) - 1):
                unavailable.append(key)
                gaps.update(spec["gaps"])
                continue
            ok, why = spec["rule"](r)
            if ok:
                matched.append(spec["label"])
                evid.append(f"{spec['label']}: {why}")
                meas.update(present)
                gaps.update(spec["gaps"])
        rows.append({
            "reference_behaviours": "; ".join(matched),
            "n_reference_behaviours": len(matched),
            "matches_no_reference_behaviour": len(matched) == 0,
            "naming_evidence": " | ".join(evid),
            "supporting_measurements": "; ".join(sorted(meas)),
            "behaviours_not_assessable": "; ".join(sorted(set(unavailable))),
            "missing_measurements": "; ".join(
                f"{g} ({NOT_COMPUTED[g]})" for g in sorted(gaps)
                if g in NOT_COMPUTED),
        })
    A = pd.DataFrame(rows, index=cat.index)
    out = pd.concat([cat, A], axis=1)
    out["literature_informed_name"] = [
        (m.split(";")[0].strip() if m else "unclassified motion pattern")
        for m in out.reference_behaviours
    ]
    out["phenotype_name"] = [
        f"{lin}" + (f" (+{n-1} further reference behaviours)" if n > 1 else "")
        for lin, n in zip(out.literature_informed_name,
                          out.n_reference_behaviours)]
    out["mechanism_caution"] = MECHANISM_CAUTION
    return out


def coverage_table(cat: pd.DataFrame) -> pd.DataFrame:
    """How often each reference behaviour was matched, and by what."""
    rows = []
    for key, spec in REFERENCE_BEHAVIOURS.items():
        lab = spec["label"]
        hit = cat.reference_behaviours.fillna("").str.contains(
            lab, regex=False)
        rows.append({
            "reference_behaviour": lab,
            "n_families_matched": int(hit.sum()),
            "families": ";".join(cat.loc[hit, "phenotype_family_id"]),
            "assessable": bool(spec["measurements"]),
            "measurements_used": "; ".join(spec["measurements"]),
            "measurements_missing": "; ".join(
                f"{g}" for g in spec["gaps"]),
        })
    return pd.DataFrame(rows).sort_values("n_families_matched",
                                          ascending=False)

