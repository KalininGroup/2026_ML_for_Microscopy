"""All tunable knobs in one place. Change values here, not in module code.

Units are SI (s, m, C). See docs/COMPETITION.md for where the numbers come from.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "runs"
FIXTURES_DIR = ROOT / "fixtures"
CHALLENGES_JSON = ROOT / "docs" / "challenges.json"

# ---- submission policy (orchestrator) ------------------------------------
# Every challenge in this competition has attempts=1 and no restart: a wrong
# answer scores 0, exactly like not answering. So confidence never vetoes a
# submission. It decides WHEN to stop refining: once confidence >= this, submit.
SUBMIT_CONFIDENCE = 0.9
# Soft deadline, wall-clock seconds after `start` (HARD_STOP_S below is the hard one).
# Challenge budget is 600 s; leave margin for the submit round-trip and approval. The agent stops asking Claude and
# align/locate stop relative to this; the final scripted stage may run on to HARD_STOP_S.
SUBMIT_DEADLINE_S = 540.0
# Align/locate stop this long before SUBMIT_DEADLINE_S, so the final (measure) stage still gets to run:
# a real measurement late beats a skipped one. Together with HARD_STOP_S the final stage gets at least 80 s, more than
# the p90 of a live measure stage (53 s; median 16 s, max 105 s; 34 run_stage('measure') calls, 2026-12-17 traces).
FINAL_STAGE_RESERVE_S = 30.0
# The instrument refuses every request but submit once the run clock passes this (stages before the last one stop at
# SUBMIT_DEADLINE_S - FINAL_STAGE_RESERVE_S): the stage fails soft and finalize submits. Our clock is an upper bound
# on the server's: the server leaves out the time it waits for its engine (docs/challenges.json scoring notes; live
# um-mems-pitch scored 757.1 at 269 s on our clock, so <= 139 s on the server's). So stopping at 590 s on ours keeps the
# submit inside the 600 s budget. Margin 10 s > one call in flight (p99 5.8 s, n=3905 live calls) + submit (0.6 s).
HARD_STOP_S = 590.0
# Actions (set/act/submit) per run. A scored run's challenge entry carries its own budget, which wins.
ACTION_BUDGET = 180
# Non-submit writes are refused once this many actions are left. Live um-pic-grating-pitch and um-lens-period: 180
# writes went through, the 181st got 409 budget_spent and the session was gone (submit: 404). 1 is for the submit,
# 1 spare in case the run ends at the budget itself. Writes the server refused (422) count as used too.
ACTION_RESERVE = 2
# Seconds a human gets to answer the y/N submit prompt before we keep waiting
# (time keeps counting: approvals cost score).
APPROVAL_TIMEOUT_S = 60.0

# ---- instrument ----------------------------------------------------------
MAX_RPS = 15.0  # server allows 20/s per key; stay under it
RATE_BURST = 20  # requests we may send back to back before MAX_RPS applies (server allows bursts of 40)
WD_MARGIN_M = 2e-4  # keep stage wd this far above wdMin (touch alarm = -50)
IMAGE_SHAPE = (768, 1024)  # /image is always this shape, even at reduced scan res
# Retries: 429 / 503 (busy, capacity) mean the server did not process the request, so the wrapper resends
# with no attempt limit. Calls stop retrying (and raise, so the stage fails soft and finalize still runs)
# once the instrument's elapsed time passes these limits:
RETRY_UNTIL_S = SUBMIT_DEADLINE_S  # every call except submit
SUBMIT_RETRY_UNTIL_S = 1800.0  # submit keeps trying; the server ends it with run_over, not 503
CONNECT_RETRY_S = 900.0  # opening a sandbox / starting a run (the run clock is not running yet)
TRANSPORT_RETRY_PAUSE_S = 2.0  # pause after a network error or 502/504 (no Retry-After)

# ---- server outages (outage.py) ------------------------------------------
OUTAGE_PATIENCE_S = 240.0  # keep repeating one step for this long; a run lasts 600 s, so later is hopeless anyway
OUTAGE_PAUSE_S = 2.0  # between tries, if the server does not say how long to wait

# ---- align: column (align/column.py) -------------------------------------
# Knobs run from -1 to 1 (no unit). Bigger steps beat meter rounding; smaller steps follow the curve better.
GUN_STEP = 0.15  # how far each gun knob is nudged to see which way is up
# Width w of gun transmission T = exp(-(knob - best)^2 / w) on the real microscope: tilt knobs 0.06, shift knobs
# 0.10, in all 17 align rounds of the scored runs of 2026-12-17 (fit error < 1e-3). With them and the peak at 1,
# steps on 3 knobs are enough (4-5 writes). If the readings disagree, the widths are measured, then rounds run.
GUN_WIDTH_TILT = 0.06
GUN_WIDTH_SHIFT = 0.10
ALIGN_MAX_WRITES = 30  # cap for one align_column call (normal: 4-5 real, 8 fake); the old code's worst live run used 29
GUN_MAX_JUMP = 0.6  # longest single move per knob, so one bad reading can't throw us far off
GUN_MAX_ROUNDS = 4  # fallback rounds if the formula does not hold: 9-10 writes each; the budget is 180 per run
GUN_GOOD_ENOUGH = 0.98  # stop at this share of beam current: more costs time and barely helps the image
GUN_MIN_GAIN = 0.02  # a round that gains less than this halves the step
# First read of the panel meters, before the frame time is known: longer than the longest start frame of the 16
# challenges (1024x768 at 1.5 us = 1.95 s). Instrument time, and the server leaves its own engine time out of t.
ALIGN_FIRST_WAIT_S = 2.0
PANEL_SETTLE_MARGIN_S = 0.05  # wait one frame + this before reading a panel meter (instrument time, not a write)
METER_STEP = 0.2  # nudge for the aperture and stigmator-centre knobs (the real meters were checked up to here)
METER_MAX_JUMPS = 4  # 1 write each, after 2 probes; recorded real meters needed 1 jump 52 of 58 times, never over 3
WOBBLE_GOOD_ENOUGH_PX = 0.3  # the panel shows 0.1 px steps
STIG_SHIFT_GOOD_ENOUGH_PX = 0.1

# ---- align: focus (align/focus.py) ----------------------------------------
FOCUS_MIN_SIGNIFICANCE = 4.0  # real frames: empty views stay below 1, a pad 1.2 mm out of focus gives 4, in focus 29
# locate's focus search (focus.focus_target / bracket_search) starts from the stage wd readout, not from the focus:
# every scored challenge starts 0.3-0.65 mm out of focus. In-focus setting minus wd in the 16 scored runs of
# 2026-12-17 (locate sweep; the measure stage's own focus where it ran, at 30 um after the stigmator): 14 runs
# -0.02 to -0.19 mm (median -0.08); um-asic-m3-width +0.55 / +0.75 mm; um-pic-spiral-pitch's locate sweep
# ran off to +0.7 mm, its measure stage found -0.13 to -0.17 mm. Sandbox autofocus at the 100x map (fixtures/mini,
# seed 1, coarse at that view): asic +0.04, photonic -0.09, metalens +0.11, soimems -0.32 mm.
# So: 5 readings 0.1 mm apart over wd -0.3 .. +0.1 mm, step on past an end while it still scores high (m3), then a
# reading 25 um either side of the parabola's peak. Simulated on score curves fitted to the 29 recorded real locate
# sweeps (scripts/focus_sim.py): median error 15 um with 7.3 images, the old +-1 mm 5 + 3 + 3 search 22 um with 10.
FOCUS_WD_OFFSET_M = -100e-6
FOCUS_STEP_M = 100e-6
FOCUS_POINTS = 5
FOCUS_FINE_M = 25e-6  # about the old third round's spacing (31 um)
FOCUS_END_RATIO = 0.5  # keep stepping past an end that still scores this share of the best (bracket_search)
FOCUS_MAX_LOOKS = 13  # 13 images + 1 final write: never more writes than the old 11-image autofocus + its move

# ---- locate: stage map (locate/overview.py) -------------------------------
OVERVIEW_MAG = 100.0  # lowest the control allows: one frame is 1.27 x 0.95 mm
OVERVIEW_STAGE_Y_M = 1.4e-4  # frames at +/- this stageY together cover the whole +/-0.6 mm stage
# Beam settings locate switches to, because challenges start with very different voltages and detectors.
# photonic, metalens: their surface is an insulator and charges up. Live at 6.5 kV, the grating view was pure white
# after 5 images; at 1.5 kV the brightness did not move at all in 8 images, and the column stayed aligned.
# soimems: the backscatter detector makes the metal pads outshine the comb, so always use the standard one.
LOCATE_BEAM = {
    "photonic": {"hv": 1500.0, "detector": "etd"},
    "metalens": {"hv": 1500.0, "detector": "etd"},
    "soimems": {"hv": 2500.0, "detector": "etd"},  # fingers keep their size under repeated imaging here; at 15 kV they grow
}
LOCATE_KEEP_BEAM = ("um-pic-spiral-pitch",)  # the spiral is buried: a weak beam would not reach it
# One map frame instead of two (saves a write and an image) where every recorded real map (11 live + sandbox maps,
# runs/live-traces/live-2026-12-17, frames_raw) found the same target from one frame as from both: the lens, its
# test field and the spiral sit within 0.11 mm of stage y 0 and the metal window at y +0.04..+0.06 mm, so a frame
# centred at 0 (+-0.47 mm) holds them with room to spare; bond pads sit in rows at y +-0.52 mm, outside a centred
# frame, and the -0.14 mm frame found a pad on all 8 asic maps (the +0.14 one did too, in the other row). Two
# frames stay for the combs (one frame alone picked a spot off the comb on 2 maps), the gratings (one frame put the
# right grating's wide end 20-40 um off, more than the 15 um view) and the cladding (0.4 mm out).
OVERVIEW_TILES_Y = {
    **dict.fromkeys(("um-lens-diameter", "um-lens-period", "um-lens-pillar-diameter", "um-pic-spiral-pitch",
                     "um-asic-m1-width", "um-asic-m2-width", "um-asic-m3-width", "um-asic-m4-width"), (0.0,)),
    "um-asic-pad": (-OVERVIEW_STAGE_Y_M,),
}
# How locate focuses on its target (writes / requests, after the map):
#   "search": 5 readings around wd - 0.1 mm + 2 fine (focus.focus_target defaults): ~8 / 15
#   "quick":  3 readings 0.1 mm apart around wd - 0.1 mm, parabola, no fine round: 4 / 7 (more only off the window)
#   "none":   no image; focus set to wd + FOCUS_WD_OFFSET_M in the write that moves onto the target: 1 / 1
# Fake, measure after align at the true target with the focus off by d (dev seeds 1-3): lens diameter, MEMS pitch, bond pad and spiral passed 3/3 with unchanged requests at d = 0,
# +-60, +-120 um; the others needed more requests or failed at +-120. Real in-focus minus (wd - 0.1 mm) for those
# four: lens -0.01, MEMS pitch +0.07, pad +0.04..+0.06, spiral (measure stage) -0.03..-0.07 mm: inside +-0.12.
# "quick" vs "search" on curves fitted to the real sweeps (scripts/focus_sim.py): median error 25 vs 14 um,
# P(> 50 um) 0.26 vs 0.22 (old 11-image search: 22 um, 0.33); the fake measure stages lost no pass at +-60 um.
# um-lens-diameter stays "quick": the fake's lens is 10x smaller than the real one (74 um view, not 726 um), and
# fake seed 8, whose focus is 0.35 mm from wd - 0.1 mm, then failed the full pipeline. On the real lens (0.7 um
# pixels, in focus 0.01 mm from wd - 0.1 mm) "none" should do: worth 3 images if the team accepts that.
LOCATE_FOCUS = dict.fromkeys(("um-mems-pitch", "um-asic-pad", "um-pic-spiral-pitch"), "none")
LOCATE_FOCUS_DEFAULT = "quick"
# Settings known from an earlier run of the same challenge: {challenge id: {"x": m, "y": m, "focus": m (optional)}}.
# locate.solve then sets them in one write and checks one frame for edges instead of mapping. Empty: nothing reused.
LOCATE_KNOWN: dict[str, dict[str, float]] = {}
COMB_FOCUS_OFFSET_M = 35e-6  # focus this far along the comb, so the measured spot stays fresh (30 um view, comb ~150 um)
FOCUS_FOV_M = 120e-6  # view width for focusing on the target: shows a whole pad, so there are edges in view

# ---- harness -------------------------------------------------------------
# Seeds with seed % HOLDOUT_MODULUS == 0 are held out: nobody tunes on them.
# The harness skips them unless you pass --include-holdout (final evaluation only).
HOLDOUT_MODULUS = 5
DEFAULT_DEV_SEEDS = (1, 2, 3, 4, 6, 7, 8, 9)
# Offline runs have no real latency: the harness estimates live wall time as the sum over requests of these seconds
# per call kind. Fitted on the live traces of 2026-12-17 (runs/live-traces/live-2026-12-17, 39 runs, scored and
# sandbox): least squares of the time between two logged calls (set/act/acquire/submit) on the calls in between,
# 4784 intervals, LLM turns and 19 stalls > 15 s left out. So the numbers include the client's compute between calls.
#   set 0.65 s (n=2825), act 0.46 s (n=22), submit 0.64 s (n=13).
#   acquire 2.15 s (n=1924) through semtwin's Session.acquire (readouts + wait + image). Instrument.acquire skips that
#     readouts: 0.34 s less (live A/B, asic seed 1, n=20 interleaved, 1.69 -> 1.35 s median), so 1.81 s. Frame time
#     barely matters: median 1.94 s at dwell 0.6 us up to 2.10 s at 1.5 us (1024x768, n=283 and 944).
#   wait 0.57 s: the calls between logged calls (n=1343), about 85 % of them the column stage's settle waits.
#   readouts / state / controls / schema 0.34 s: what dropping one readouts saved in the A/B above.
# Check on the 22 scripted live runs: predicted 2289 s in total, measured 2196 s (old 1.5 s x requests: 3585 s).
# Our clock runs ahead of the server's (it leaves out its engine waits), so this overestimates the scored time.
LIVE_S_PER_CALL = {"acquire": 1.81, "set": 0.65, "act": 0.46, "submit": 0.64, "wait": 0.57,
                   "readouts": 0.34, "state": 0.34, "controls": 0.34, "schema": 0.34}
# What the score counts: wall time since the start MINUS the time the server waited for its engine (scoring notes in
# docs/challenges.json; organisers' guide). So engine waits (rendering a frame, applying a setting) are free; our side
# counts: client CPU between requests (measured offline as ledger.client_s) and the non-engine part of each request
# (network round trip, image download, server overhead). The live traces hold only the wall time per call, so they
# cannot split a request into engine wait and the rest: SCORED_S_PER_REQUEST is NOT measured. Bounds: live
# um-mems-pitch scored 757.1, so its counted time was <= 139 s of 269 s wall, with 246 requests and 10 s of LLM calls:
# <= 0.52 s per request. 0.15 s is one long-distance HTTPS round trip plus a little server time: an assumption until a
# trace with the server's run.time_used (now in every ledger snapshot) calibrates it.
SCORED_S_PER_REQUEST = 0.15

# ---- Claude agent (orchestrator/agent.py) --------------------------------
LLM_MODEL = "claude-opus-5-5"
LLM_EFFORT = "high"  # low | medium | high | xhigh | max. Team choice for the scored runs.
LLM_FAST = True  # speed="fast": ~2.5x output speed at 2x price; wall clock counts in the score.
LLM_MAX_TURNS = 40  # hard stop on agent loop iterations per run
LLM_MAX_TOKENS = 16000
LLM_IMAGE_MAX_PX = 512  # downscale frames before sending to Claude (tokens = latency)
# Run align -> locate -> measure -> get_state before the first LLM call. In all 16 scored runs of 2026-12-17 Claude's
# first 4 turns asked for exactly these (64 turns, 47 s of LLM latency, all on the scored clock).
AGENT_PRELUDE = True
# Worst-case actions per heavy agent tool; a tool is refused when it could leave fewer than MIN_WRITES_LEFT of the
# 180 (orchestrator/agent.py). Live scored traces of 2026-12-17, max seen per call, rounded up: align 29, locate 16,
# measure 31 (um-lens-pillar-diameter), autofocus 12, align_column 13. refocus is the measure module's contract
# (measure/refocus.py MAX_WRITES = 30; the old one took 39-71). measure_feature only scans a frame: 0 actions in all
# 68 calls. Targets once the per-module budget work lands: align <= 20, locate <= 12, refocus <= 29.
TOOL_WRITES = {"refocus": 30, "run_stage/align": 30, "run_stage/locate": 20, "run_stage/measure": 35,
               "autofocus": 15, "align_column": 15}
# Worst-case wall seconds per heavy tool in the same traces (max seen, rounded up). The scored clock leaves out
# engine waits, so it runs slower than wall time (um-mems-pitch scored 757 => t <= 139 s at 269 s wall): these are
# upper bounds. refocus: 30 actions at the slowest rate seen (um-pic-cladding, 374 s for 71 actions = 5.3 s each).
TOOL_SECONDS = {"refocus": 160, "run_stage/align": 70, "run_stage/locate": 75, "run_stage/measure": 110,
                "autofocus": 35, "align_column": 50}

# ---- warm start from an earlier run (recorded.py) -------------------------
# Set the column knobs and focus recorded in an earlier run of the same challenge in one write, check the meters,
# and fall back to the normal pipeline if they are off. Off until the team agrees it is within the rules and one
# run on a second key has shown that the settings carry over.
USE_RECORDED_SETTINGS = False

# Scripted pipeline: measure again when the reading is doubtful (orchestrator.retry_measure).
MEASURE_RETRIES = 2  # one refocus-and-measure, one locate-again-and-measure
MEASURE_RETRY_BELOW = 0.75  # scored 2026-12-17: every submitted reading at confidence <= 0.67 was wrong
MEASURE_RETRY_UNTIL_S = 300.0  # a retry takes 30-100 s; leaves the submit deadline (540 s) well clear
MEASURE_RETRY_MAX_WRITES = 100  # refocus (<= 30) + one solve (<= 40) must still fit in the 180-action budget
