"""Scan-or-wait scheduling: rule baselines and a Claude tool-using agent.

Task (one episode = one heating ramp + constant-temperature hold):
  The user wants N_TARGET sharp images AT the hold temperature. A frame is "sharp" if the
  lateral drift range inside the frame is below QUALITY_NM (1 px). The tip has a budget of
  MAX_SCANS frames (wear) and frames only count if they finish inside the hold window.
  Every decision step the controller either scans (one 128-s frame) or waits.

Score = sharp frames (capped at N_TARGET) - 0.25 * wasted frames - TIME_COST * minutes from hold
start until the episode ends (target reached, budget spent or hold over). A wasted frame
costs as much as 5 minutes of instrument time.

The twin provides, at decision time, a causal forecast of the in-frame lateral drift range
for frames starting now or later (median and 90% upper bound from the posterior), built from
holder-sensor history up to now plus the known programme (hybrid forecast).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

N_TARGET = 4
MAX_SCANS = 7
QUALITY_NM = 3.9  # one pixel at 1 um / 256 px
STEP_S = 60.0
TIME_COST = 0.05  # per minute of instrument time after hold start


def lateral_range(D, i0, n):
    seg = D[i0:i0 + n, :2]
    return float(np.hypot(*(seg.max(0) - seg.min(0))))


INPUT_MODE = "offset"   # "relax" reproduces the first (biased) implementation


def input_forecast(u_meas, sp, i0, g, tau_g, tau_c=np.inf, mode=None):
    from .reduced import hybrid_input
    return hybrid_input(u_meas, sp, i0, g, tau_g, tau_c, mode=mode or INPUT_MODE)


@dataclass
class Episode:
    session: object          # experiment.Session (truth + config)
    fit: object              # sensor-driven reduced twin (with posterior samples)
    input_model: tuple       # (gain, tau) for the hybrid input forecast
    n_draws: int = 40
    t: float = 0.0
    scans: list = field(default_factory=list)  # dicts with start, range_true, sharp, in_hold
    log: list = field(default_factory=list)

    def __post_init__(self):
        s = self.session
        self.grid = s.truth.sensors["t"]
        self.prog = s.truth.programme
        self.hold = self.prog.hold_windows[0]
        self.t = float(self.prog.t_knots[1])          # episode starts at ramp start
        self.t_end = float(self.hold[1])
        self.frame = int(s.cfg.frame_time)
        self.u = s.input_signal(self.fit.input_name)
        self.sp = s.input_signal("setpoint")
        self.rng = np.random.default_rng(0)
        S = self.fit.samples
        self.draw_idx = self.rng.choice(len(S["taus"]), self.n_draws, replace=False)
        self._fc_cache = {}

    # ---------- observations available to controllers ----------
    def _draws_for(self, i0):
        key = i0
        if key not in self._fc_cache:
            self._fc_cache.clear()          # keep only the current decision time (memory)
            u_hat = input_forecast(self.u, self.sp, i0, *self.input_model)
            S = self.fit.samples
            from .reduced import design
            draws = []
            for i in self.draw_idx:
                F = design(self.grid, u_hat, S["taus"][i])
                draws.append((F @ S["beta"][i].T)[:, :2].astype(np.float32))   # lateral only
            self._fc_cache[key] = np.array(draws)

    def forecast(self, lead_s_list):
        """Forecast in-frame lateral range (nm) for frames starting at now+lead (causal)."""
        i0 = int(self.t)
        R = self.draw_ranges()
        out = []
        for lead in lead_s_list:
            j = i0 + int(lead)
            if j >= R.shape[1]:
                out.append(dict(lead_min=lead / 60, median_nm=None, p90_nm=None)); continue
            r = R[:, j]
            out.append(dict(lead_min=round(lead / 60, 1), median_nm=round(float(np.median(r)), 2),
                            p90_nm=round(float(np.percentile(r, 90)), 2)))
        return out

    def draw_ranges(self):
        """(n_draws, n_t - frame) in-frame lateral ranges of the forecast for each start time."""
        from scipy.ndimage import maximum_filter1d, minimum_filter1d
        i0 = int(self.t)
        if i0 not in self._fc_cache:
            self._draws_for(i0)
        key = ("rng", i0)
        if key not in self._fc_cache:
            D = self._fc_cache[i0]                       # (draws, n_t, 2)
            W = self.frame
            # window [j, j+W): forward-looking running max/min via origin shift
            mx = maximum_filter1d(D, W, axis=1, origin=-(W // 2))
            mn = minimum_filter1d(D, W, axis=1, origin=-(W // 2))
            n = D.shape[1] - W + 1
            r = np.hypot(*(mx[:, :n] - mn[:, :n]).transpose(2, 0, 1))
            self._fc_cache[key] = r.astype(np.float32)
        return self._fc_cache[key]

    def status(self):
        s = self.session
        i0 = int(self.t)
        good = sum(sc["sharp"] and sc["in_hold"] for sc in self.scans)
        return dict(
            time_min=round(self.t / 60, 2),
            setpoint_K=round(float(self.sp[i0]), 2),
            hold_window_min=[round(self.hold[0] / 60, 2), round(self.hold[1] / 60, 2)],
            minutes_until_hold_end=round((self.t_end - self.t) / 60, 2),
            sensor_readings_K={k: round(float(s.truth.sensors[k][i0]), 2)
                               for k in ["S1_heater_tc", "S2_holder_centre", "S3_holder_edge", "S4_holder_base"]},
            scans_used=len(self.scans), scans_left=MAX_SCANS - len(self.scans),
            sharp_frames_in_hold=good, target=N_TARGET,
            last_scan=self.scans[-1]["observed"] if self.scans else None,
            frame_duration_min=round(self.frame / 60, 2), quality_threshold_nm=QUALITY_NM,
        )

    # ---------- actions ----------
    def done(self):
        good = sum(sc["sharp"] and sc["in_hold"] for sc in self.scans)
        return (self.t + self.frame > self.t_end) or len(self.scans) >= MAX_SCANS or good >= N_TARGET

    def scan(self):
        i0 = int(self.t)
        D = self.session.truth.drift
        rng_true = lateral_range(D, i0, self.frame)
        in_hold = (self.t >= self.hold[0]) and (self.t + self.frame <= self.hold[1])
        sharp = rng_true < QUALITY_NM
        # what the operator would see: blur estimate from the image (true + 15% noise), not the truth
        observed = dict(start_min=round(self.t / 60, 2), blur_estimate_nm=round(rng_true * float(self.rng.normal(1, 0.15)), 2),
                        counted_as_hold_frame=bool(in_hold))
        self.scans.append(dict(start=self.t, range_true=rng_true, sharp=bool(sharp), in_hold=bool(in_hold), observed=observed))
        self.t += self.frame
        return observed

    def wait(self, minutes):
        minutes = float(np.clip(minutes, 0.5, 60))
        self.t = min(self.t + minutes * 60, self.t_end)
        return dict(waited_min=minutes, time_min=round(self.t / 60, 2))

    def score(self):
        good = sum(sc["sharp"] and sc["in_hold"] for sc in self.scans)
        bad = len(self.scans) - good
        t_done = None
        cnt = 0
        for sc in self.scans:
            if sc["sharp"] and sc["in_hold"]:
                cnt += 1
                if cnt == N_TARGET:
                    t_done = (sc["start"] + self.frame - self.hold[0]) / 60
        t_end = (self.scans[-1]["start"] + self.frame) if (self.scans and (good >= N_TARGET or len(self.scans) >= MAX_SCANS)) else self.t_end
        minutes = max(0.0, (t_end - self.hold[0]) / 60)
        return dict(sharp=int(min(good, N_TARGET)), wasted=int(bad),
                    score=float(min(good, N_TARGET) - 0.25 * bad - TIME_COST * minutes), minutes_used=round(minutes, 2),
                    minutes_after_hold_start_to_target=t_done,
                    scan_starts_min=[round(sc["start"] / 60, 1) for sc in self.scans],
                    ranges_nm=[round(sc["range_true"], 1) for sc in self.scans])


# ---------------- rule-based controllers ----------------

def mpc_best_wait(ep: Episode, waits_min=range(0, 21), return_values=False, quality_nm=None):
    """Expected score of 'wait w minutes, then scan back-to-back' under the twin posterior
    draws (vectorised over draws); returns the best w in minutes."""
    values = {}
    q = QUALITY_NM if quality_nm is None else quality_nm   # a tuned margin absorbs systematic twin bias
    R = ep.draw_ranges()
    i0 = int(ep.t)
    good0 = sum(sc["sharp"] and sc["in_hold"] for sc in ep.scans)
    left = MAX_SCANS - len(ep.scans)
    need = N_TARGET - good0
    best_w, best_v = 0, -np.inf
    for w in waits_min:
        starts = i0 + w * 60 + ep.frame * np.arange(left)
        starts = starts[(starts + ep.frame <= ep.t_end) & (starts < R.shape[1])]
        if len(starts) == 0:
            v = min(good0, N_TARGET) - TIME_COST * max(0, ep.t_end - ep.hold[0]) / 60
        else:
            sharp = R[:, starts] < q                 # (draws, J)
            cg = np.cumsum(sharp, 1)
            reached = cg >= need
            stop = np.where(reached.any(1), reached.argmax(1), len(starts) - 1)  # index of last frame taken
            n_taken = stop + 1
            g = np.minimum(cg[np.arange(len(stop)), stop], need) + good0
            bad = n_taken - (cg[np.arange(len(stop)), stop])
            done_early = reached.any(1) | (n_taken + len(ep.scans) >= MAX_SCANS)
            t_finish = np.where(done_early, starts[stop] + ep.frame, ep.t_end)
            v = float(np.mean(np.minimum(g, N_TARGET) - 0.25 * bad - TIME_COST * np.maximum(0, t_finish - ep.hold[0]) / 60))
        values[w] = v
        if v > best_v + 1e-9:
            best_w, best_v = w, v
    if return_values:
        return best_w, values
    return best_w


def run_rule(ep: Episode, rule: str, param: float | None = None):
    while not ep.done():
        in_hold = ep.t >= ep.hold[0]
        if rule == "immediate":           # scan as soon as the hold starts
            act = in_hold
        elif rule == "fixed_wait":        # wait `param` minutes after hold start
            act = ep.t >= ep.hold[0] + param * 60
        elif rule in ("twin_median", "twin_p90"):
            if not in_hold:
                act = False
            else:
                f = ep.forecast([0])[0]
                v = f["median_nm"] if rule == "twin_median" else f["p90_nm"]
                act = v is not None and v < param
        elif rule in ("twin_mpc", "twin_mpc_cal"):   # receding-horizon planner on the twin's posterior draws
            act = in_hold and mpc_best_wait(ep, quality_nm=param) == 0
        elif rule == "oracle":            # knows the true drift
            act = in_hold and lateral_range(ep.session.truth.drift, int(ep.t), ep.frame) < QUALITY_NM
        else:
            raise ValueError(rule)
        if act:
            ep.scan()
        else:
            # jump straight to hold start when it is far away
            ep.wait(max(STEP_S, ep.hold[0] - ep.t) / 60 if not in_hold else STEP_S / 60)
    return ep.score()


# ---------------- Claude agent ----------------

SYSTEM = f"""You operate an atomic force microscope during a heated-stage experiment.
The sample stage follows a programmed temperature ramp and then a constant-temperature hold.
Thermal drift moves the tip relative to the sample; while it is fast, scanned images are blurred/distorted.

Goal: acquire {N_TARGET} sharp frames during the hold. A frame takes about 2.1 minutes and is sharp
only if the lateral drift range within it is below {QUALITY_NM} nm (1 pixel). Only frames that start
and finish inside the hold window count. The tip budget is {MAX_SCANS} frames in total; blurred frames
waste budget and cost a 0.25 penalty each. Instrument time is also expensive: you lose {TIME_COST} points
per minute from the start of the hold until the episode ends (target reached, budget spent or hold over).
Score = sharp frames (max {N_TARGET}) - 0.25 x wasted frames - {TIME_COST} x minutes after hold start.

Tools: get_status (time, programme, sensors, budget), forecast_drift (a calibrated digital twin's
forecast of the in-frame lateral drift range for frames starting at given lead times, with median and
90th-percentile; the twin is good but not perfect), scan (acquire one frame now), wait (let time pass).
After each scan you get an image-based blur estimate (noisy, roughly +-15%).
Act efficiently: use one tool per turn and keep reasoning short. The episode ends automatically when
the target is reached, the budget is spent or the hold ends."""

TOOLS = [
    {"name": "get_status", "description": "Current time, programme, holder sensor readings, budget and results so far.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "forecast_drift",
     "description": "Digital-twin forecast of the in-frame lateral drift range (nm) for a frame starting after each lead time (minutes, 0-30).",
     "input_schema": {"type": "object", "properties": {"lead_minutes": {"type": "array", "items": {"type": "number"},
                                                                        "description": "lead times in minutes"}},
                      "required": ["lead_minutes"], "additionalProperties": False}},
    {"name": "scan", "description": "Acquire one frame now (takes one frame duration).",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "wait", "description": "Wait for the given number of minutes (0.5-60) without scanning.",
     "input_schema": {"type": "object", "properties": {"minutes": {"type": "number"}}, "required": ["minutes"],
                      "additionalProperties": False}},
]


PLAN_TOOL = {"name": "evaluate_plan",
             "description": "Using the twin's posterior forecast, the expected final score of the plan 'wait w minutes, then scan back-to-back until done', for each w given (minutes, 0-30). Assumes the twin is right; frames before the hold do not count.",
             "input_schema": {"type": "object", "properties": {"wait_minutes": {"type": "array", "items": {"type": "number"}}},
                              "required": ["wait_minutes"], "additionalProperties": False}}


def run_claude(ep: Episode, model="claude-opus-5-5", max_turns=60, effort="medium", verbose=True, planner_tool=False):
    import anthropic

    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": "A new heating experiment is starting. Begin."}]
    usage = dict(input=0, output=0, cache_read=0, cache_write=0, turns=0)
    transcript = []
    for _ in range(max_turns):
        if ep.done():
            break
        resp = client.beta.messages.create(
            model=model, max_tokens=4000, system=SYSTEM, tools=TOOLS + ([PLAN_TOOL] if planner_tool else []), messages=messages,
            output_config={"effort": effort}, cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        u = resp.usage
        usage["input"] += u.input_tokens; usage["output"] += u.output_tokens
        usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        usage["turns"] += 1
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "refusal":
            transcript.append(dict(event="refusal")); break
        calls = [b for b in resp.content if b.type == "tool_use"]
        texts = [b.text for b in resp.content if b.type == "text" and b.text.strip()]
        if not calls:
            transcript.append(dict(event="no_tool", text=" ".join(texts)[:300]))
            messages.append({"role": "user", "content": "Please continue by calling one of the tools."})
            continue
        results = []
        for c in calls:
            if ep.done():
                out = {"info": "episode finished"}
            elif c.name == "get_status":
                out = ep.status()
            elif c.name == "forecast_drift":
                leads = [float(x) for x in (c.input.get("lead_minutes") or [0])][:8]
                out = {"time_min": round(ep.t / 60, 2), "forecast": ep.forecast([max(0, min(30, x)) * 60 for x in leads])}
            elif c.name == "evaluate_plan" and planner_tool:
                ws = sorted({int(round(max(0, min(30, float(x))))) for x in (c.input.get("wait_minutes") or [0])})[:31]
                # waits are counted from now; scanning never starts before the hold
                w_min = int(np.ceil(max(0.0, ep.hold[0] - ep.t) / 60))
                ws_eff = [max(w, w_min) for w in ws]
                _, vals = mpc_best_wait(ep, waits_min=sorted(set(ws_eff)), return_values=True)
                out = {"time_min": round(ep.t / 60, 2),
                       "expected_score": {str(w): round(vals[we], 3) for w, we in zip(ws, ws_eff)},
                       "note": "waits are counted from now; when called before the hold, scanning starts no earlier than the hold"}
            elif c.name == "scan":
                out = ep.scan()
            elif c.name == "wait":
                out = ep.wait(float(c.input.get("minutes", 1)))
            else:
                out = {"error": "unknown tool"}
            transcript.append(dict(t_min=round(ep.t / 60, 2), tool=c.name, input=c.input, result=out,
                                   note=" ".join(texts)[:200]))
            if verbose:
                print(f"  t={ep.t/60:6.1f} {c.name} {json.dumps(c.input)} -> {json.dumps(out)[:160]}", flush=True)
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return ep.score(), usage, transcript
