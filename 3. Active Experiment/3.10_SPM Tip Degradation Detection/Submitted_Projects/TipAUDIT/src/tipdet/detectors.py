"""Trivial causal baselines: numbers to beat, not serious detectors.

Each one reduces the incoming line to ONE number (a "health signal"), then asks how
unusual that number is compared with the earlier lines of the same scan.

Every detector follows the organizers' protocol:

    detector = Detector(scan_info)
    p_deg, class_probs = detector.step(y, row_trace, row_retrace)   # y = 0, 1, 2, ...

and only ever uses the lines it has been handed so far.
"""

from collections import deque

import numpy as np

N_CLASSES = 5
EPS = 1e-6


def even_class_probs(p_deg):
    """p(clean) = 1 - p_deg; the rest split evenly over the four damage classes."""
    probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
    probs[0] = 1.0 - p_deg
    return probs


def first_possible_onset(n_lines):
    """The organizers draw the onset strictly between 10 % and 90 % of the scan
    (lines 103-921 of 1024), so no alarm can be right before this line."""
    return int(0.1 * n_lines) + 1


class RunningZDetector:
    """p_deg from a robust z-score of one per-line feature against its own past.

    feature(y) -> short median over the last `smooth` lines -> compared with the
    median and spread (MAD) of all feature values older than `guard` lines.
    p_deg = z / (z + z_half), so p_deg = 0.5 when the feature is z_half spreads away.

    Subclasses implement feature(row_trace, row_retrace) -> float.
    """

    smooth = 5      # lines in the short-term median (rejects single-line glitches)
    guard = 10      # most recent lines kept out of the reference
    warmup = 60     # reference lines needed before any score
    z_half = 10.0   # z-score mapped to p_deg = 0.5
    two_sided = True

    def __init__(self, scan_info):
        self.start = first_possible_onset(int(scan_info.get("n_lines", 1024)))
        self.values = []                       # feature per line, in order
        self.recent = deque(maxlen=self.smooth)
        self.z = []                            # kept for plots and explanations

    def feature(self, row_trace, row_retrace):
        raise NotImplementedError

    def step(self, y, row_trace, row_retrace):
        if y != len(self.values):
            raise ValueError("lines must arrive in order, starting at 0")
        value = float(self.feature(np.asarray(row_trace, dtype=np.float64),
                                   np.asarray(row_retrace, dtype=np.float64)))
        self.values.append(value)
        self.recent.append(value)
        z = 0.0
        reference = self.values[:max(y + 1 - self.guard, 0)]
        if y >= self.start and len(reference) >= self.warmup:
            centre = np.median(reference)
            spread = 1.4826 * np.median(np.abs(np.asarray(reference) - centre)) + EPS
            z = (np.median(self.recent) - centre) / spread
            z = abs(z) if self.two_sided else max(z, 0.0)
        self.z.append(float(z))
        p_deg = float(z / (z + self.z_half))
        return p_deg, even_class_probs(p_deg)


class TraceRetraceDetector(RunningZDetector):
    """Signal: how much trace and retrace disagree on this line (log rms, nm)."""

    def feature(self, row_trace, row_retrace):
        difference = row_trace - row_retrace
        difference = difference - np.median(difference)
        return np.log(np.sqrt(np.mean(difference ** 2)) + EPS)


class SharpnessDetector(RunningZDetector):
    """Signal: steepest slopes on this line (log of the 99th percentile of
    |height step between neighbouring pixels|). A blunt tip rounds edges off."""

    def feature(self, row_trace, row_retrace):
        line = 0.5 * (row_trace + row_retrace)
        return np.log(np.percentile(np.abs(np.diff(line)), 99.0) + EPS)


class LineChangeDetector(RunningZDetector):
    """Signal: how much this line differs from the previous one (log rms, nm),
    after removing the height offset between them."""

    def __init__(self, scan_info):
        super().__init__(scan_info)
        self.previous = None

    def feature(self, row_trace, row_retrace):
        line = 0.5 * (row_trace + row_retrace)
        if self.previous is None:
            self.previous = line
            return np.log(EPS)
        change = line - self.previous
        self.previous = line
        change = change - np.median(change)
        return np.log(np.sqrt(np.mean(change ** 2)) + EPS)


class AlwaysAtLineDetector:
    """Blind guess: raise the alarm at a fixed line whatever the data says.
    Shows what the penalty rules alone give you (and why FAR must be checked)."""

    line = 512

    def __init__(self, scan_info):
        pass

    def step(self, y, row_trace, row_retrace):
        p_deg = 1.0 if y >= self.line else 0.0
        return p_deg, even_class_probs(p_deg)


class SpikeDetector:
    """Catches sudden tip changes (fracture, second apex, debris) one line after they happen.

    Idea. From one scan line to the next the sample changes smoothly, so the height
    step between consecutive lines, d(y) = z(y) - z(y-1), is nearly the same for
    neighbouring lines. If the tip changes at line c, line c is suddenly imaged with a
    bigger tip, and d(c) stands out from d(c-1) and d(c+1):

        J(x) = d(c) - (d(c-1) + d(c+1)) / 2        (known once line c+1 has arrived)

    A bigger tip can only ADD height, so a tip change gives J > 0 wherever the line
    crosses a feature and J < 0 nowhere. Ordinary scene structure gives both signs.

        up, down = total of J above / below the noise band, in noise units
        score    = up * (up / (up + down + C1)) ** P       one-sided surges only
        ratio    = score / (largest score earlier in this scan + C0)

    p_deg rises with the largest ratio seen so far (the alarm stays on).
    """

    K = 3.5      # noise band half-width, in standard deviations of J
    P = 4        # how strongly two-sided changes are discounted
    C1 = 20.0    # keeps tiny surges from looking perfectly one-sided
    C0 = 30.0    # floor of the reference, in noise units
    HALF = 4.0   # ratio mapped to p_deg = 0.5

    def __init__(self, scan_info):
        self.start = first_possible_onset(int(scan_info.get("n_lines", 1024)))
        self.lines = deque(maxlen=4)     # last four combined lines
        self.sigmas = deque(maxlen=4)
        self.scores = []                 # score per line (0 until four lines exist)
        self.reference = 0.0             # largest score up to three lines ago
        self.best = 0.0
        self.explain = []                # (up, down, score, ratio) per line, for plots

    def step(self, y, row_trace, row_retrace):
        trace = np.asarray(row_trace, dtype=np.float64)
        retrace = np.asarray(row_retrace, dtype=np.float64)
        difference = trace - retrace
        offset = np.median(difference)
        sigma = 1.4826 * np.median(np.abs(difference - offset)) / np.sqrt(2.0) + EPS
        # Pointwise minimum removes the feedback tail of whichever direction was descending.
        self.lines.append(np.minimum(trace, retrace + offset))
        self.sigmas.append(sigma)
        up = down = score = ratio = 0.0
        if len(self.lines) == 4:
            z0, z1, z2, z3 = self.lines
            jump = (z2 - z1) - 0.5 * ((z1 - z0) + (z3 - z2))
            jump = jump - np.median(jump)
            noise = np.sqrt(5.0) * float(np.mean(self.sigmas))
            up = float(jump[jump > self.K * noise].sum() / noise)
            down = float(-jump[jump < -self.K * noise].sum() / noise)
            score = up * (up / (up + down + self.C1)) ** self.P
            if len(self.scores) >= 3:
                self.reference = max(self.reference, self.scores[-3])
            ratio = score / (self.reference + self.C0)
        self.scores.append(score)
        self.explain.append((up, down, score, ratio))
        if y >= self.start + 1:  # the candidate onset is the previous line
            self.best = max(self.best, ratio)
        p_deg = self.best / (self.best + self.HALF)
        return p_deg, even_class_probs(p_deg)


_NETS = {}


def _net(name):
    """Load network weights once per process."""
    if name not in _NETS:
        import torch
        from .model import load_net
        torch.set_num_threads(1)   # one core per scan; scans run in parallel
        _NETS[name] = load_net(name)
    return _NETS[name]


def _event_net(name):
    """Load the damage-type classifier once per process."""
    key = ("event", name)
    if key not in _NETS:
        import torch
        from .model import load_event_net
        torch.set_num_threads(1)
        _NETS[key] = load_event_net(name)
    return _NETS[key]


def squash(logit):
    """Logit -> (0, 1) without ever rounding to exactly 1 (keeps thresholds meaningful)."""
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0) / 4.0))


class CnnDetector:
    """Small causal CNN over the last 33 lines (see model.py), trained on simulated scans.

    Each line the network answers "is tip damage visible in the lines I can see?".
    p_deg is the highest answer so far (the alarm stays on). No alarm is possible
    before the first line on which an onset can occur.
    """

    MODEL = "cnn_v2"

    def __init__(self, scan_info, model=None):
        import torch
        from .model import StreamingTipNet, prepare
        self._torch, self._prepare = torch, prepare
        self.stream = StreamingTipNet(_net(model or self.MODEL))
        self.pixel = float(scan_info["pixel_size_nm"])
        self.start = first_possible_onset(int(scan_info.get("n_lines", 1024)))
        self.best = 0.0
        self.outputs = []          # raw network outputs per line, for plots and finalize

    def step(self, y, row_trace, row_retrace):
        torch = self._torch
        trace = torch.tensor(np.array(row_trace, dtype=np.float32)).reshape(1, -1)
        retrace = torch.tensor(np.array(row_retrace, dtype=np.float32)).reshape(1, -1)
        out = self.stream.step(self._prepare(trace, retrace, self.pixel)[:, 0]).numpy().astype(np.float64)
        self.outputs.append(out)
        if y >= self.start:
            self.best = max(self.best, float(squash(out[0])))
        p_deg = self.best
        damaged = np.exp(out[2:6] - out[2:6].max())
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg * damaged / damaged.sum()
        return p_deg, probs


_SETTINGS = {}


def combined_settings():
    """Constants written by scripts/calibrate_combined.py (from the training scans only)."""
    if "combined" not in _SETTINGS:
        import json
        from .model import MODEL_DIR
        _SETTINGS["combined"] = json.loads((MODEL_DIR / "combined.json").read_text())
    return _SETTINGS["combined"]


class CombinedDetector:
    """Spike alarm OR network alarm, whichever fires first. This is our main detector.

    Two alarms watch every line:
      spike    one-line upward jump (SpikeDetector). Fast: fires on the line after an
               abrupt tip change. Evidence = log(ratio / t_spike).
      network  causal CNN over the last 33 lines (CnnDetector). Slower, but sees gradual
               blunting and changes without a sudden jump. Its score is the lowest damage
               logit of the last K lines (the suspicion must persist; one odd line is
               ignored). Evidence = (score - t_cnn) / 4.
    Each scan is its own control: no onset is possible in the first 10 % of a scan, so if
    the network is already suspicious there (some scenes simply look blunt), that start-up
    excess over a typical clean scan is subtracted from every later score.
    t_spike and t_cnn are set so that both alarms together stay within the false-alarm
    budget on clean training scans (scripts/calibrate_combined.py). Evidence above 0
    means alarm; p_deg = sigmoid(largest evidence so far), so the alarm is p_deg > 0.5.
    self.explain keeps both evidences per line; self.fired_by names the alarm that fired.

    Damage type (Phase 4). Until the alarm, and while lines are still coming in after it,
    the type is the network's per-line guess averaged since the alarm. Once enough lines
    after the alarm exist, and again on the last line, a second small network (EventNet)
    looks at the window of lines around the alarm and names the type.

    finalize() (after the last line) returns the tip radius per line and a levelled,
    tip-corrected surface, see reconstruct.py.
    """

    def __init__(self, scan_info):
        from .model import RECEPTIVE_LINES
        settings = combined_settings()
        self.k = int(settings["k"])
        self.t_spike = float(settings["t_spike"])
        self.t_cnn = float(settings["t_cnn"])
        self.typical_startup = float(settings["typical_startup"])
        self.spike = SpikeDetector(scan_info)
        self.cnn = CnnDetector(scan_info, model=settings["model"])
        self.start = self.spike.start
        self.context = RECEPTIVE_LINES   # lines before the network sees a full window
        self.startup = []                # network logits on the guaranteed-healthy lines
        self.excess = 0.0                # start-up excess subtracted from later scores
        self.recent = deque(maxlen=self.k)
        self.best = -15.0
        self.explain = []                # (spike evidence, network evidence) per line
        self.fired_by = None             # ("spike" | "network", line)
        self.event_model = settings.get("event_model")
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.pixel = float(scan_info["pixel_size_nm"])
        self.traces, self.retraces = [], []   # every line so far (for the type and finalize)
        self.type_sum = np.zeros(N_CLASSES - 1)   # per-line type log-probabilities since the alarm
        self.type_probs = None           # EventNet's answer, once available

    def _classify_event(self):
        """Damage-type probabilities from the lines around the alarm (all already scanned)."""
        import torch
        from .model import event_window, prepare_event
        trace, retrace, exists = event_window(np.stack(self.traces), np.stack(self.retraces), self.fired_by[1])
        with torch.no_grad():
            x = prepare_event(torch.from_numpy(trace)[None], torch.from_numpy(retrace)[None],
                              torch.from_numpy(exists)[None], self.pixel)
            logits = _event_net(self.event_model)(x)[0].numpy().astype(np.float64)
        probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def step(self, y, row_trace, row_retrace):
        self.traces.append(np.array(row_trace, dtype=np.float32))
        self.retraces.append(np.array(row_retrace, dtype=np.float32))
        self.spike.step(y, row_trace, row_retrace)
        self.cnn.step(y, row_trace, row_retrace)
        logit = float(self.cnn.outputs[-1][0])
        self.recent.append(logit)
        if self.context <= y < self.start:
            self.startup.append(logit)
            self.excess = max(0.0, float(np.median(self.startup)) - self.typical_startup)
        ratio = self.spike.explain[-1][3] if y >= self.start + 1 else 0.0
        e_spike = max(float(np.log(max(ratio, 1e-9) / self.t_spike)), -15.0)
        e_cnn = -15.0
        if len(self.recent) == self.k:
            e_cnn = max((min(self.recent) - self.excess - self.t_cnn) / 4.0, -15.0)
        self.explain.append((e_spike, e_cnn))
        if y >= self.start:
            self.best = max(self.best, e_spike, e_cnn)
            if self.fired_by is None and self.best > 0:
                self.fired_by = ("spike" if e_spike >= e_cnn else "network", y)
        p_deg = float(squash(4.0 * min(self.best, 30.0))) if y >= self.start else 0.0   # sigmoid(best)
        class_logits = self.cnn.outputs[-1][2:6].astype(np.float64)   # the network's per-line type guess
        if self.fired_by is not None:
            from .model import EVENT_AFTER
            self.type_sum += class_logits - class_logits.max() - np.log(np.exp(class_logits - class_logits.max()).sum())
            since = y - self.fired_by[1] + 1
            if self.event_model and (since == EVENT_AFTER or y == self.n_lines - 1):
                self.type_probs = self._classify_event()
            class_logits = self.type_sum / since
        damaged = np.exp(class_logits - class_logits.max())
        damaged = damaged / damaged.sum() if self.type_probs is None else self.type_probs
        probs = np.empty(N_CLASSES)
        probs[0] = 1.0 - p_deg
        probs[1:] = p_deg * damaged
        return p_deg, probs

    def finalize(self):
        """Tip radius per line and surface estimate, from the lines already scanned."""
        from .reconstruct import fit_radius_curve, reconstruct_surface
        log_radius = np.array([out[6] for out in self.cnn.outputs], dtype=np.float64)
        alarm = self.fired_by[1] if self.fired_by is not None else None
        radius = fit_radius_curve(log_radius, alarm, self.start, context=self.context)
        surface = reconstruct_surface(np.stack(self.traces), np.stack(self.retraces), radius, self.pixel)
        return {"tip_radius_per_line": radius.astype(np.float32), "surface": surface}


class CnnOnlyDetector(CnnDetector):
    """The network alone, with the model named in models/combined.json (for comparison)."""

    def __init__(self, scan_info):
        super().__init__(scan_info, model=combined_settings()["model"])
