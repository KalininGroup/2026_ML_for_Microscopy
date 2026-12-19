"""Block `tasks`: what Claude is told about each task (official README 3.13 + team protocol + team findings).
`frame_keys`: the skillkit metrics shown to Claude frame by frame (all are stored in metrics.jsonl). `reference`: team
protocol and findings first, then methods from the literature and the EDMORE aligner (decision 0004).

Dependency order (team rule, 16 Dec, decisions 0014 and 0018):
    center_c2_aperture -> eucentric_height -> tem_autofocus -> find_particles -> raster_count
Every skill runs its prerequisites ITSELF, in that order, before its own work (cheap check first, correction only when
needed), through the kit primitives listed in PREREQ_KIT. static_check rejects a draft that does not call them from
run() in that order. A frozen skill in out/ that does not follow this rule is wrong by default: its code is NOT shown
to Claude as an upstream example; the prerequisites come from the kit.

The official bench is a different thing: it runs the tasks in its own order (tem_autofocus, eucentric_height,
center_c2_aperture, find_particles, raster_count) and never resets the column between tasks (`prepare` sets the stage,
the magnification and the sample; eucentric_height and center_c2_aperture call twin.randomize, which misaligns beam
shift, C2, height, gun...). So every skill starts on a column the previous program left misaligned: that is why each
one must run its prerequisites. The factory reproduces this start (chain start: twin.randomize + leftovers)."""
from __future__ import annotations

from . import bus

# The dependency chain (factory order, upstream first).
ORDER = ["center_c2_aperture", "eucentric_height", "tem_autofocus", "find_particles", "raster_count"]

# Kit primitive that runs each prerequisite skill. kit_autofocus does not exist yet: it will be extracted from the
# validated tem_autofocus skill; until then find_particles and raster_count drafts are rejected (chain validated in
# order, decision 0018).
KIT_OF = {"center_c2_aperture": "kit_centre_c2", "eucentric_height": "kit_eucentric", "tem_autofocus": "kit_autofocus"}
AVAILABLE_KIT = {"kit_centre_c2", "kit_eucentric", "kit_autofocus"}
# kit calls that run other prerequisites themselves, in the team order: calling kit_autofocus alone satisfies
# C2 -> eucentric -> autofocus (calling them before it would repeat ~45 s of C2 + eucentric)
IMPLIES = {"kit_autofocus": ["kit_centre_c2", "kit_eucentric"]}

COMMON = [
    "Measure, then correct only what is out of tolerance (EDMORE AutoAligner: every step measures, corrects only if "
    "needed, then measures again). A correction that is not needed costs frames and can make things worse.",
    "Calibrate every response you rely on during the run (sign, gain, rotation, flip): a small known step of the "
    "control, the measured response, a 2x2 matrix (EDMORE autoalign.jacobian). Never hard-code a rotation, a sign or "
    "a correction factor measured on earlier seeds.",
    "Mechanical backlash: approach every final stage position (and lens value) from the same side (kit_goto, "
    "kit_lens).",
    "Frames are the cost: 1-5 s each at meso level; score = success / (1 + mean time / 300 s); the factory stops a "
    "seed after 150 s (failure). Prefer few, small frames (256-512 px) for measurements, check the elapsed time before "
    "every retry, and stop as soon as the measured error is well inside the tolerance.",
    "Never leave a lens or the stage at a test value: when a measurement is rejected, return to an explicit prior "
    "value (the best measured one), never to whatever the column holds now.",
]

ILLUMINATION = (
    "TEAM PROTOCOL 1, illumination before any measurement: the column arrives misaligned (beam tilt ~4 mrad, beam "
    "shift off, objective aperture 8-15 mrad off, A1 ~250 nm, intensity 0.695 after raster_count). At 190-200 kx the "
    "frame is then dark or uniform (survey flags no_beam, uniform) and any measurement returns noise. Recover the "
    "beam first: go down to ~20 kx, find it (spread with the intensity, spiral of beam-shift steps), centre it with "
    "beam shift (calibrated 2x2 Jacobian, kit_centre_beam) to < 5-10 % of the field, set the intensity so the mean is "
    "within +-15 % of a target with no saturation. When going back up in magnification, recentre at each step and "
    "keep the previous beam shift if a recentring loses the beam (lit fraction drops). Unblanking alone does not help.")


def protocol0(task: str) -> str:
    deps = TASKS[task]["depends"]
    if not deps:
        return ("TEAM PROTOCOL 0, prerequisites (dependency order centre C2 -> eucentric height -> autofocus -> "
                "find particles -> raster): %s has no prerequisite skill; it starts the chain." % task)
    steps = []
    for d in deps:
        k = KIT_OF.get(d)
        if k in AVAILABLE_KIT:
            steps.append("%s(m) (%s)" % (k, d))
        elif k:
            steps.append("%s(m) (%s; NOT IN THE KIT YET: this task cannot be built until it exists)" % (k, d))
        else:
            steps.append("the %s procedure" % d)
    if "kit_autofocus" in [KIT_OF.get(d) for d in deps] and "kit_autofocus" in AVAILABLE_KIT:
        steps = ["kit_autofocus(m) (it runs the validated kit_centre_c2 -> kit_eucentric -> tem_autofocus itself, "
                 "~80 s, and leaves the lens at focus and the beam tilt coma-free: call it ALONE, calling C2 or "
                 "eucentric before it repeats ~45 s)"]
    return ("TEAM PROTOCOL 0, prerequisites first (team rule, enforced by the static check: a draft that does not "
            "call them from run(), in this order, is rejected before any test): recover the beam (protocol 1), then "
            "%s, then this task's own work. Each kit call checks cheaply first and corrects only when needed. Never "
            "write your own version of a prerequisite and never skip one because the bench does not score it: the "
            "column arrives misaligned on every seed." % ", then ".join(steps))


REF = {
    "center_c2_aperture": [
        ILLUMINATION,
        "TEAM PROTOCOL 1, tolerances to verify after the correction: beam centre offset < 5-10 % of the field of view, "
        "mean image intensity within +-15 % of the target counts, no saturation. Insert / keep C2, acquire at low "
        "magnification, centre of mass of the beam, beam shift only if the offset exceeds the tolerance, re-check.",
        "kit_centre_c2(m) is the proven C2 centring (aperture Jacobian + Broyden, ~6 s when already centred, ~18 s "
        "otherwise; every chain seed starts with the C2 0.3-1.3 off, tolerance 0.01). Start from it.",
        "EDMORE AutoAligner.step_beam (Apache-2.0), at ~20 kx: (1) find the beam: if no focused spot is visible, "
        "spread it (beam diameter ~0.9-1.6 x field) and shift it back with beam shift by its centroid offset; (2) "
        "centre the focused spot (diameter ~0.02 x field) with beam shift, using a 2x2 beam-shift Jacobian measured on "
        "the spot; (3) spread the beam (~0.9 x field): its centroid offset now comes from the C2 aperture, so move "
        "m.optics.aperture_mechanisms.C2.position with its own measured Jacobian (probe step ~2 um, each step limited "
        "to ~6 um), keep the best position, go back to it if the error grows; (4) recentre the spot with beam shift. "
        "Targets: spot < 0.02 and spread < 0.01 field half-widths.",
        "Never calibrate on a spot clipped by the camera edge (it underestimates the clipped axis, the beam then "
        "oscillates); use a large calibration step and update the Jacobian by Broyden after every move.",
        "Beam off the field at the start (bench seed 1000): search before measuring (spread the beam, then a spiral "
        "of beam-shift steps, as in Align Genie); retract C2 only as a last resort and reinsert it.",
        "Measure the beam at a fixed focus; do not change the objective or Z here.",
    ],
    "eucentric_height": [
        ILLUMINATION,
        "TEAM PROTOCOL 3, bounded loop: measure the residual height, correct Z, re-measure; at most 3 rounds. Trust a "
        "shift only if the cross-correlation peak is clearly above the background (normalised peak > 0.3); on a "
        "featureless field or under strong drift, move the stage a little to a textured area instead of correcting on "
        "noise. Stop when the residual is < 0.2 um (bench tolerance 0.5 um). Never 'abort': on the bench an abort "
        "scores as a failure; return to the best Z measured instead.",
        "kit_eucentric(m) is the proven height correction (calibrated two-lens beam-tilt pair at ~20 kx, Z corrected "
        "against the measured defocus; bench seeds 1000-1009 10/10, worst 0.056 um). It needs a lit, centred beam "
        "(C2 first) but NOT a focused objective: the height is measured from the lens response, so it comes before "
        "the autofocus in the chain.",
        "Calibrate the sign and the gain of Z against the measured defocus with one known Z step: a wrong sign sends Z "
        "tens of um away (team draft, bench seed 1000). Errors up to ~15 um: start at low magnification with a tilt "
        "small enough to keep the shift in the correlation window, then refine.",
        "Only move Z when the x-pair and y-pair estimates agree; blanked or off-field beam (survey flags no_beam, "
        "beam_off_centre, beam_clipped) makes the phase correlation return random shifts.",
        "Alternative: stage-tilt method (SerialEM Rough/Fine eucentricity): lateral image shift = dz sin(alpha) for "
        "tilts of a few degrees. More frames and tilt backlash: fallback only.",
    ],
    "tem_autofocus": [
        ILLUMINATION,
        "TEAM DECISION 16 Dec 22:00 (replaces the 16:50 beam-tilt decision), method: CONTRAST MINIMUM at ~200 kx with "
        "a COMA-FREE ALIGNMENT. Hand-tuned v9 (factory_workflow/candidates): v8 was 8/10 on bench 1000-1009 with the "
        "prerequisites and coma removal; v9 fixes the final-sweep centring. Steps: kit_centre_c2, kit_eucentric, lens to "
        "0 (approached from below); kit_pivot_cal; condensed beam at 200 kx (intensity search 0.40-0.47, >= 80 % of the "
        "frame lit, > 500 counts/px, 256 px, 1 s); contrast metric = variance of (1 px blur - 12 px blur)/local mean in "
        "the eroded lit area; coarse sweep +-4.5 um (1.5 um steps, extended at an edge) and medium sweep (250 nm steps), "
        "parabola fits; kit_coma_free; final sweep +-1 um, 9 points, ONE parabola through all of them; every defocus "
        "approached from below.",
        "KEY PHYSICS FINDING 16 Dec (twin ground truth, all 10 bench seeds): with the beam tilted by t off the coma-free "
        "axis, the contrast minimum sits 2*Cs*t^2 UNDER true focus (Cs = 1.2 mm; 2*Cs = 2.4 nm per mrad^2). t is hidden "
        "and random per seed (1.7-6.6 mrad -> 7-106 nm): predicted 81/41/75/21/11/89/8/45/7/106 nm, measured 84/85/67/"
        "3/7/75/5/21/9/174 nm. A constant bias correction cannot fix it (v7, +53 nm: 8/10). Measure t and remove it: "
        "tilting by +-w shifts the contrast-minimum lens value by -8*Cs*(t.w) (kit_coma_free, w = 5 mrad, coma 6.6 -> "
        "0.9 mrad). Objective astigmatism is NOT the cause (A1 ~290 nm cancelled from truth: offset unchanged, -181 -> "
        "-172 nm); the native run_objective_auto_stigmator fails on this specimen (no Thon rings) and its legality is "
        "open: do not use it.",
        "FINDING 16 Dec, final sweep: (a) its vertex follows the sweep CENTRE when the centre is off the true minimum "
        "(v8 bench: error vs centre offset r = 0.85, 1001 +57 nm, 1009 -58 nm): after removing tilt t the minimum moves "
        "UP by 2*Cs*|t|^2, so centre the final sweep at (medium estimate + 2*Cs*|t|^2) (v9: 3/3 on 1009/1001/1006, "
        "+28/-2/+12 nm; a second re-centred sweep moved it by 1-6 nm only); (b) a +-150 nm fine sweep sits in the flat "
        "bottom of the curve (1 percent variation, noise level; v6 train 3/6, -120..+47 nm); +-1 um, 9 points is stable; "
        "(c) a FLAT curve (normalised curvature < 1.0 per um^2, contrast floor ~5x higher, seed 1009) is not a parabola "
        "over +-1 um: fit the 5 lowest points; (d) the offset does NOT depend on the specimen area (8 areas: -12..+23 nm).",
        "FINDING 16 Dec, beam tilt moves the illuminated area (pivot points off, 6-8 px per mrad at 8300x): compensate "
        "with the beam shift from kit_pivot_cal (residual 0 px). Under the bench guard device values are proxies: build "
        "Point(x, y) directly (kit_set_point), never type(current)(x, y) (v8 crashed on every seed).",
        "SUPERSEDED 16 Dec: 'contrast-minimum scan rejected' (run 90de) was measured at 60-100 kx without a condensed "
        "beam (dip 1-2 percent). At 200 kx with the condensed beam the contrast ratio over +-1 um is 1.4-6x. The beam-tilt "
        "method (below, findings of runs bdab/273c/86f7) is also biased by coma, by about Cs*(w^2 + 3 t^2) for wobble w: "
        "fallback only, and only after kit_coma_free.",
        "TEAM FINDINGS (runs bdab, 273c, 86f7): (a) the confirming pair must not use a larger tilt than the fine pair "
        "(2.5 mrad confirm gave +117 nm where the 2.0 mrad fine pair gave +15 nm); (b) dose at 190 kx 300-500 counts "
        "per pixel: at ~105 counts errors grew to 30-63 nm with a bias; (c) phase-correlate the whole frame binned to "
        "512 px, not a central crop (same seed and start: -31.5 nm vs -116.6 nm); (d) a measurement beats a guess: a "
        "jump guard may compare a fine pair with the prior only when the prior was itself measured (run 273c seed 6: "
        "a good pair rejected against an unmeasured -15 um prior -> -14934 nm); (e) protect every beam recentring: "
        "kit_centre_beam can send the beam off the field at 46-95 kx (dab1 it1: beam shift 2.5 -> 3.8 um, frame dark, "
        "no measurement at all); restore the previous shift when the lit fraction drops.",
        "TEAM PROTOCOL 4, precision: target |defocus| <= 25 nm (bench tolerance 50 nm). Check the confidence of every "
        "measurement (correlation peak q, linearity of the pair, common lit area) and never apply a correction from a "
        "measurement that fails it.",
        "Beam-tilt method (Koster 1989; EDMORE tem_twin3/autofunctions.beam_tilt_autofocus, Apache-2.0): tilting the "
        "beam by +t and -t (m.optics.deflectors.beam_tilt, mrad) shifts the image by about 2*defocus*t. Measure the "
        "shift by phase correlation on flattened frames, along x and y. Choose t so the shift stays within ~20 px. "
        "Calibrate the image rotation between the tilt axes and the camera axes rather than assume it.",
        "Before measuring, check that the field has specimen contrast (std of a 4x4-binned frame > 1.2 sqrt(mean)); "
        "otherwise a hole, vacuum or no beam: move the stage or restore the beam.",
    ],
    "find_particles": [
        ILLUMINATION,
        "TEAM PROTOCOL 2, detection sensitivity: check the illumination first (beam centred < 5-10 % of the field, "
        "mean within +-15 % of the target, no clipped or dark frame). From size_nm and the frame area, define an "
        "expected range of counts and a minimum detection confidence. Too few: dark/empty frame, wrong threshold or "
        "wrong defocus; too many: noise, clumps or edge fringes. Positions are scored within 3 um of the START "
        "position: never move to another area; re-tune on the same field.",
        "TEAM DECISION 16 Dec 23:30 (teammate audit with twin ground truth), "
        "method: ONE frame, NO x/y move. After kit_autofocus (lens at focus), set the lens to focus - 5 um, 8300x, "
        "spread beam (intensity 0.8: corners lit; at 0.6 they are dark), one 4096 px frame (1.75 nm/px, 7.1 um field: "
        "covers the whole +-3 um search area), exposure 8 s (1 s: 168 particles matched, 8 s: ~970; the twin's time per "
        "frame does not grow with exposure: ~1.5 s for small frames, ~30 s for 4096 px 8 s). Positions = stage READING "
        "at the start + rotated pixel offsets from the frame centre.",
        "AUDITED FACT: the camera -> specimen mapping is KNOWN and right: 84 deg rotation, mirrored y, metadata pixel "
        "size (fitted on 404 matched particles at 8300x: residual 6 nm, scale 0.9988). Do not measure a 2x2 matrix "
        "with stage moves: every x/y stage move reaches the picture at a hidden scale 0.84 +- 0.12 drawn per move while "
        "the readback reports the commanded move. That hidden error, not the mapping, made F1 ~0.004 in every earlier "
        "iteration (lessons blaming rotation/flip/scale were chasing it).",
        "AUDITED FACT, detection: at -5 um a particle is a dark core with a light Fresnel brim. Segment the DARK CORE "
        "only (z < -2.5 MAD, seed < -4, 6 nm closing, fill holes): sizes within ~3 % with no factor (|deviation| "
        "segmentation inflates sizes ~37 % and splits cubes). Then compute the bench's own measures: equivalent "
        "diameter (rod (1.5 d^2 L)^(1/3), cube 1.24 sqrt(area), sphere 1.128 sqrt(area)), aspect (L/d for rods, 1 for "
        "cubes AND spheres), and filter with exactly size_nm and aspect. Mean F1 over the 6 request types 0.61 -> 0.69. "
        "Remaining error: cube edges breaking into thin pieces read as small needles.",
        "AUDITED LIMIT (twin source + live test): the hidden stage error accumulates over every move since the twin "
        "started and is never reset (0.5 um after one bench pass, 3.4 um after a day); check() uses the stage READING "
        "saved by prepare, so any absolute position carries that pre-existing offset, which a skill cannot measure. "
        "Shifting positions by the true offset (factory-only check) takes F1 from 0.00 to 0.61-0.79. Z off eucentric "
        "adds ~1 um per 20 um (removed by the eucentric prerequisite). Validate on a freshly started twin.",
        "Detection: round particles: scikit-image blob_log with sigma from size_nm (r ~ sqrt(2) sigma); needles: "
        "threshold relative to the background noise (k x MAD), regionprops, aspect = major / minor axis. Filter on "
        "size_nm and aspect with a small margin; thresholds relative to the frame's own noise, both contrast "
        "polarities (Au dark, oxides lighter): the bench also uses unseen specimens.",
    ],
    "raster_count": [
        ILLUMINATION,
        "TEAM DECISION 16 Dec 23:30 (teammate audit): the 2 x 2 um region fits in ONE frame at 8300x (4096 px, 7.1 um "
        "field): no tiling and no x/y move, so the hidden per-move stage scale error (0.84 +- 0.12, see find_particles) "
        "cannot misplace the window. After kit_autofocus, lens at focus - 5 um (dark cores with a Fresnel brim), spread "
        "beam, 8 s exposure; count dark-core components (find_particles detector) whose centre, mapped with the known "
        "84 deg / mirrored-y / metadata-pixel mapping from the stage READING, lies inside region_nm. Audit of the "
        "previous version on unseen seeds 3000-3002: 3/3 pass but a steady -7.6..-8.3 % under-count (a bias, find it "
        "before it meets a denser region). The pre-existing stage offset of a long-running twin shifts the window: "
        "validate on a freshly started twin.",
        "TEAM PROTOCOL 5: at each raster point, prefer calibrated image shift to stage moves; verify that the focus has "
        "not drifted (sharpness against the first tile; refocus if it drops); per-frame quality check (lit, not "
        "saturated, plausible count) and re-acquire a bad frame rather than discard it.",
        "Reuse the pixel -> stage calibration and the detector of find_particles.",
        "Montage (SerialEM, MIST): tiles with 10-15 % overlap, serpentine in one direction (backlash); register "
        "neighbours by phase correlation of the overlaps, fall back on the stage-predicted position on textureless "
        "overlaps.",
        "Count each particle once: keep a detection only if its centre lies in the tile's own core, or merge across "
        "tiles in stage coordinates; count only centres inside region_nm.",
        "No constant correction factor (raw/true went from 1.24 to 0.98 between runs). Over-counts come from false "
        "maxima: mask holes and their edge fringes, estimate any correction within the frame itself.",
        "Time: the region is ~2 x 2 um; a 2048 px frame at 20 kx is ~3 um wide. Use the fewest frames that resolve the "
        "smallest particles; derive the pixel size from the frame metadata.",
    ],
}

BENCH_START = ("The official bench never resets the column between tasks: this skill starts on the column the "
               "previous program left, misaligned (the factory reproduces it on every seed: twin.randomize, leftovers).")

TASKS = {
    "center_c2_aperture": dict(
        start="Au on holey carbon, ~20 kx, C2 aperture off centre (seeded randomize). " + BENCH_START,
        goal="Centre the C2 aperture.", success="misalignment metric < 0.01.",
        params="none", returns="a dict (free content)", truth_keys=["c2Aperture"],
        frame_keys=["mean", "lit_frac", "centre_dx", "centre_dy", "centre_off", "eccentricity", "touches_edge"],
        reference=REF["center_c2_aperture"], depends=[]),
    "eucentric_height": dict(
        start="Au on holey carbon, TEM imaging, ~100 kx, hidden eucentric-height error. " + BENCH_START,
        goal="Set stage Z to the eucentric height.", success="abs(eucentric error) < 0.5 um.",
        params="none", returns="a dict (free content)", truth_keys=["eucentricZ_um", "defocus_nm"],
        frame_keys=["contrast", "laplacian_var", "shift_dx_px", "shift_dy_px", "shift_ok"],
        reference=REF["eucentric_height"], depends=["center_c2_aperture"]),
    "tem_autofocus": dict(
        start="Au on holey carbon, TEM imaging, ~200 kx, objective defocus 0.5-3 um either way (seeded). The bench "
              "sets only the defocus: the beam is usually not visible at 200 kx at the start (randomized column, "
              "intensity 0.695 left by raster_count). " + BENCH_START,
        goal="Bring the objective lens to Gaussian focus.", success="abs(true defocus) < 50 nm at the end.",
        params="none", returns="a dict (free content)", truth_keys=["defocus_nm"],
        frame_keys=["contrast", "laplacian_var", "tenengrad", "hf_frac", "thon_first_min_per_nm"],
        reference=REF["tem_autofocus"], depends=["center_c2_aperture", "eucentric_height"]),
    "find_particles": dict(
        start="MgO/Au/ZnO powder, 20 kx, stage at a random start position (x, y within +-2 um). " + BENCH_START,
        goal="Find every particle whose equivalent diameter is within size_nm and whose aspect (length / width; 1 for "
             "round particles) is within aspect, inside the 6 x 6 um square centred on the START stage position "
             "(+-3000 nm in x and y). Return their centres.",
        success="F1 >= 0.6. A returned position matches a true particle when it lies within 0.5 x that particle's "
                "equivalent diameter + 5 nm (about 10-35 nm): the pixel -> stage mapping (rotation, flip, scale, "
                "offset) must be right to a few nm over the whole area. Every unmatched position lowers precision, "
                "every missed particle lowers recall. Keep the run short: score = success / (1 + mean time / 300 s).",
        params="size_nm=[min,max], aspect=[min,max]",
        returns='{"positions_nm": [[x, y], ...]}: ABSOLUTE stage coordinates in nm, i.e. the same frame and units '
                'as m.specimen.stage.position (x, y) * 1e9. Not pixels, not relative to the start position.',
        truth_keys=[], frame_keys=["lit_frac", "centre_off", "n_particles", "diam_nm_median", "aspect_median"],
        reference=REF["find_particles"], depends=["center_c2_aperture", "eucentric_height", "tem_autofocus"]),
    "raster_count": dict(
        start="Au on holey carbon, 20 kx, stage at a random position. " + BENCH_START,
        goal="Tile the 2 x 2 um region with images, stitch, and count the particles whose centre lies in the region.",
        success="abs(count - true count) / true count <= 15 %. Keep the run short: score = success / (1 + mean time / 300 s).",
        params="region_nm=[x0, y0, x1, y1]: ABSOLUTE stage coordinates in nm (same frame as "
               "m.specimen.stage.position * 1e9)",
        returns='{"count": int}', truth_keys=[],
        frame_keys=["lit_frac", "n_particles", "particle_area_frac", "shift_dx_px", "shift_dy_px"],
        reference=REF["raster_count"],
        depends=["center_c2_aperture", "eucentric_height", "tem_autofocus", "find_particles"]),
}


def prereq_kit(task: str) -> list[str]:
    """Kit calls a draft of `task` must make from run(), in order (checked by static_check)."""
    return [KIT_OF[d] for d in TASKS.get(task, {}).get("depends", []) if d in KIT_OF]


def describe(task: str) -> str:
    t = TASKS[task]
    ref = "\n".join("- " + r for r in [protocol0(task)] + t["reference"] + COMMON)
    dep = ""
    if t["depends"]:
        dep = "\nPrerequisite skills (dependency order, run by this skill itself): %s." % " -> ".join(t["depends"])
    text = ("# Task: %s\nStart: %s\nGoal: %s\nSuccess: %s\nParameters: %s\nReturns: %s%s\nReference methods:\n%s"
            % (task, t["start"], t["goal"], t["success"], t["params"], t["returns"], dep, ref))
    bus.emit("tasks", "prompt", "spec", chars=len(text))
    return text


def upstream(task: str) -> list[dict]:
    """Prerequisites of `task` and the kit primitive that runs each one. The code of frozen skills in out/ is not
    shown any more: none of them follows protocol 0, so they are wrong by default (decision 0018)."""
    out = [{"task": d, "kit": KIT_OF.get(d), "available": KIT_OF.get(d) in AVAILABLE_KIT}
           for d in TASKS[task]["depends"]]
    bus.emit("tasks", "prompt", "upstream", found=[u["task"] for u in out if u["available"]],
             missing=[u["task"] for u in out if not u["available"]])
    return out


def upstream_text(task: str) -> str:
    us = upstream(task)
    if not us:
        return ""
    parts = ["# Prerequisites (in chain order; call them from run() before your own work)"]
    for u in us:
        if u["available"]:
            parts.append("- %s: call %s(m) from the skillkit (do not rewrite it)." % (u["task"], u["kit"]))
        elif u["kit"]:
            parts.append("- %s: %s(m) is not in the kit yet; this task waits until the %s skill is validated and "
                         "turned into that primitive." % (u["task"], u["kit"], u["task"]))
        else:
            parts.append("- %s: run its procedure from the reference methods." % u["task"])
    return "\n".join(parts)
