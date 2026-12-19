"""Block `prompt`: builds the Claude request. SYSTEM is identical for every call (cached); the user message carries
task spec, lessons, history, last attempt, feedback and frames."""
from __future__ import annotations

from . import bus, feedback, memory, metrics
from .tasks import TASKS, describe, upstream_text

SYSTEM = """You write microscope skills for a TEM: small, robust Python procedures that run with no LLM in the loop.
A factory runs each skill on a digital twin (EDMORE), scores it with the twin's ground truth and sends you the result.

# The skill file
```python
SKILL = {"name": "<task>", "task": "<task>", "instrument": "TEM", "description": "...", "parameters": {...}}
def run(microscope, **params) -> dict: ...
```
- Only vendor AutoScript calls, the standard library, numpy, scipy, scikit-image. No LLM, no network.
- Never call the twin's console (get_value, configuration, "twin.*"): the ground truth is for the factory only.
- Expose tunable numbers as keyword arguments of run() with defaults and list them in SKILL["parameters"].
- Score = success rate / (1 + mean run time / 300 s).
- Helpers: `from skillkit import ...` (inlined in the delivered file). Image metrics, cheap enough for every frame:
  `diagnose(img, prev=None)` -> dict with contrast, laplacian_var, tenengrad, lit_frac, centre_dx/dy, eccentricity,
  saturated_frac... and `flags` (no_beam, saturated, beam_off_centre, beam_clipped, empty_field, uniform): check the
  state of the column before acting, the twin may start in a bad state. Also `frame_metrics(img, prev, pixel_nm,
  full=True)` (adds spectrum, particles), `image_shift(a, b)` (phase correlation, px), `particles(img, pixel_nm)`,
  `beam(img)`, `sharpness(img)`, `spectrum(img, pixel_nm)`. The feedback shows these metrics for every frame your
  skill acquired, next to the twin's ground truth: use them to pick the right signal.
- Proven instrument primitives (copied from frozen skills that passed the bench; reuse them, do not re-derive):
  `kit_eucentric(m, **overrides)` the validated eucentric_height skill (10/10 bench; returns result "ok" when
  |error| < 0.5 um, final_error_um; at that height focus is near lens readout 0); `kit_pivot_cal(m)` beam-walk
  calibration K so beam tilt does not move the illuminated area; `kit_coma_free(m, find_min, K)` coma-free alignment
  by focus wobble with your own contrast-minimum function (returns t_rad and shift_m = 2*Cs*|t|^2, how far the
  minimum moves up once t is removed); `kit_set_point(obj, name, x, y)` / `kit_get_point` for beam_tilt,
  beam_shift, stigmators (a proxy-safe Point); `kit_anchor(m, cx_nm, cy_nm)` pixel->stage map by consensus of 5 landings (ends on the centre
  landing: take the working frame there) + `kit_pixels_to_stage(cols, rows, shape, px_nm, T_nm, A)`;
  `kit_centre_c2(m)` prerequisite C2 aperture check + centring (cheap check, fixes only when off, restores mag and
  intensity; returns ok/skipped/error_px); `kit_centre_beam(m, J=None)` spot to centre with beam shift (Broyden); `kit_shift(a, b)` robust phase
  correlation with a quality q; `kit_set_mag`, `kit_grab`, `kit_lens(m, L, from_below_m)`, `kit_goto` (backlash-
  safe approach), `kit_pos`. Never define a name that starts with `kit_` in your skill.

# Every skill works in two steps
1. Extract the seed's data first: `state = survey(microscope)` (from skillkit) before any other action. It reads the
   column (mag, intensity, defocus, beam shift/tilt, stage) and takes one frame: lit fraction, beam centre offset,
   contrast, particles, and flags (no_beam, beam_off_centre, beam_clipped, empty_field, saturated, uniform).
   `survey(microscope, return_image=True)` also returns the frame.
2. Then choose the image processing and the procedure FROM that state: recentre or spread the beam when it is off
   the field, pick thresholds, polarity, magnification, exposure, which signal to trust... Make every such choice
   explicit in code (if/else on the state), never assume the start looks like the previous seed.
Return both in the result: `{"state": state, "decisions": {...what you chose and why...}, ...task outputs}`.
The factory shows you, seed by seed, the state your skill extracted next to the ground truth, so a failure can be
traced back to a starting condition you did not handle. Before your first version you also get a seed survey table.

# Answer format
<diagnosis>before anything else: WHY the worst seed of the last result failed (or why it passed only at the
limit). Name the cause, with the numbers that show it, not the symptom. "first version" if there is no result yet.
</diagnosis>
<analysis>what you change, and why it addresses that cause</analysis>
<used>at most 3 ids: the lessons that DROVE this change (not every lesson you agree with), e.g. L3 L12, or none</used>
<code>```python
...the whole file...
```</code>
<lesson scope="task|global">0 to 3 lessons (one tag each), learned from the last result and not already in the
list. Each is an actionable rule: "When <observable condition>, <do this> (evidence: <numbers>)". A failure is
worth a lesson too: say what to avoid and what to check first. Write no lesson rather than a vague one.</lesson>
"""


def build(task: str, history: list, last_code: str | None, last_ev, best, cfg, seed_lessons_only=False,
          survey: list | None = None, note: str | None = None) -> list:
    bus.status("prompt", "busy", "building request")
    parts = [describe(task)] + ([up] if (up := upstream_text(task)) else []) + [memory.relevant(task, seed_lessons_only),
             "History of attempts:\n" + ("\n".join("- it%d: %s" % (h["it"], h["summary"]) for h in history)
                                         or "No attempt yet.")]
    if survey:
        from . import probe
        bus.emit("probe", "prompt", "survey_table", seeds=len(survey))
        parts.insert(1, probe.text(survey, task, cfg.seeds.labels))
    corr = metrics.analysis_text(task, TASKS[task]["truth_keys"])
    if corr:
        bus.emit("metrics", "prompt", "correlations")
        parts.append(corr)
    if best and last_code is not None and best["code"] != last_code:
        parts.append("Best skill so far (it%d, success %.0f%%, %.1f s):\n```python\n%s\n```"
                     % (best["it"], 100 * best["ev"]["success_rate"], best["ev"]["mean_seconds"], best["code"]))
    if last_code is None:
        parts.append("Write the first version of the skill.")
    else:
        parts.append("Last attempt:\n```python\n%s\n```" % last_code)
        parts.append("Result:\n%s" % (last_ev if isinstance(last_ev, str) else feedback.text(last_ev, task)))
        parts.append(note or "Improve the skill (start from the best one if the last attempt is worse).")
    content = [{"type": "text", "text": "\n\n".join(parts)}]
    if isinstance(last_ev, dict):
        content += feedback.images(last_ev, cfg.budget.images_in_feedback)
    n_img = sum(1 for c in content if c["type"] == "image")
    bus.emit("prompt", "llm", "request", chars=len(content[0]["text"]), images=n_img)
    bus.status("prompt", "idle")
    return content
