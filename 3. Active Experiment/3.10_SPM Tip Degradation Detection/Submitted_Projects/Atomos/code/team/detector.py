"""TeamDetector v1: streaming tip-damage alarm for Challenge 3.10.

Per line:
  1. features = team.features.line_features(trace, retrace, pitch)  (the tip camera)
  2. each chosen signal is fed, in its physically expected direction, to its
     own copy of the organisers' RiseTracker: a low quantile of the last 96
     informative lines compared with the 90% quantile of the scan's own lagged
     history. Comparing with a moving history (not just the first lines) copes
     with samples that change down the image.
        log_radius  up    (blunting / fracture: sharpest bump gets blunter)
        ghost_u     up    (repeated structure at a fixed shift)
        roughness   down  (a blunter tip smooths fine detail)
        log_bump_R  up    (Eryn's T1: bump radius w^2/(4h) grows; bumps can't get sharper)
  3. evidence E = max_k( weight_k * rise_k / norm_k ), norm_k = 90th percentile
     of that rise's maximum on clean TRAIN scans (so terms are comparable)
  3b. Eryn's extra terms (weights w_t4c, w_t7, w_t11 in v1_params.json; 0 = off):
        T4c  parallel weaker-partner rate rise (double-tip / debris copies on fibres)
        T7   grating edge shift in px, only on scans recognised as gratings
        T11  lower-flank slope ratio (blunting/debris on tall round features), only on
             scans recognised as TALL-ROUND or GRATING (team.shape_tests.sample_type, lines 0-96)
     E = max(E, w_t4c * T4c, w_t7 * T7, w_t11 * max(T11 - 1, 0))
  4. p_deg = E / (E + 1)  (never saturates at 1; only the ranking matters),
     p_deg = 0 before line 103 (onset is never earlier)
Weights and norms: code/team/v1_params.json, tuned on TRAIN by tools/tune_v1.py.
With weights [1, 0, 0, 0] this is exactly the organisers' baseline alarm.
class_probs: on every line but the last, a placeholder (1 - p_deg, then p_deg/4
each). On the last line, if the alarm fired (first line with p_deg >= alarm_tau),
team.fingerprint.fingerprint_v3 measures the stored rows/features around the
alarm line and the trained classifier (team.classifier, weights in
classifier_params.json) names the damage type: class_probs = [1 - p_deg,
p_deg * q1..q4]. Any failure there falls back to the placeholder.
alarm_tau in classifier_params.json must equal the scorer's tau for this alarm;
update it if the alarm changes.

Causal (lines 0..y only; the last-line classifier uses lines 0..y only),
deterministic, NumPy only.
"""

import json
import warnings
from pathlib import Path

import numpy as np

from evaluation.baseline import CONFIG as BASELINE_CONFIG, RiseTracker
from team.features import FEATURE_NAMES, line_features
from team.fingerprint import fingerprint_v3
from team.alarm_t4c import T4cStream
from team.alarm_t7 import T7Stream
from team.alarm_t11 import T11Stream
from team.shape_tests import averaged, sample_type

REF_LINES = 97                       # healthy reference lines 0-96
T11_TYPES = ("TALL-ROUND", "GRATING")   # T11 only where a lower flank shows the tip's side

try:
    from team.classifier import load_classifier
except Exception:            # classifier module missing/broken: placeholder class_probs
    load_classifier = None

_CLASSIFIER_CACHE = []       # [classifier or None], loaded once per process


def get_classifier():
    if not _CLASSIFIER_CACHE:
        clf = None
        if load_classifier is not None:
            try:
                clf = load_classifier()
            except Exception:
                clf = None
        _CLASSIFIER_CACHE.append(clf)
    return _CLASSIFIER_CACHE[0]

N_CLASSES = 5
FIRST_ALARM_LINE = 103   # onset is always >= 103

# (feature name, direction): +1 = damage raises it, -1 = damage lowers it
SIGNALS = (("log_radius", +1), ("ghost_u", +1), ("roughness", -1), ("log_bump_R", +1))
SIGNAL_INDEX = tuple(FEATURE_NAMES.index(name) for name, _ in SIGNALS)
SIGNAL_SIGN = tuple(float(sign) for _, sign in SIGNALS)

PARAMS_FILE = Path(__file__).with_name("v1_params.json")
DEFAULT_PARAMS = {"weights": [1.0, 0.0, 0.0, 0.0], "norms": [1.0, 1.0, 1.0, 1.0],
                  "w_t4c": 0.0, "w_t7": 0.0, "w_t11": 0.0}   # extra alarm terms (0 = off, v1 as tuned)


def load_params():
    params = dict(DEFAULT_PARAMS)
    if PARAMS_FILE.exists():
        params.update(json.loads(PARAMS_FILE.read_text()))
    return params


def evidence_from_rises(rises, params):
    """E from one line's rises (list) or many lines' rises (arrays): same maths."""
    if len(params["weights"]) != len(rises) or len(params["norms"]) != len(rises):
        raise ValueError("v1_params.json does not match SIGNALS: re-run tools/tune_v1.py")
    terms = [w * r / n for w, r, n in zip(params["weights"], rises, params["norms"])]
    return np.maximum.reduce(terms) if np.ndim(terms[0]) else max(terms)


class Alarm:
    """Decision logic, fed one feature vector per line. Shared by TeamDetector
    (live) and tools/tune_v1.py, so tuning and submission compute the same numbers."""

    def __init__(self, params):
        self.params = params
        self.trackers = [RiseTracker(BASELINE_CONFIG) for _ in SIGNALS]
        self.y = 0

    def update(self, feats):
        y, self.y = self.y, self.y + 1
        self.rises = [t.update(sign * feats[i])
                      for t, i, sign in zip(self.trackers, SIGNAL_INDEX, SIGNAL_SIGN)]
        evidence = float(evidence_from_rises(self.rises, self.params))
        self.evidence = evidence
        if y < FIRST_ALARM_LINE:
            return 0.0
        return evidence / (evidence + 1.0)


def rise_series(values, sign):
    """RiseTracker output for every line of one scan's feature column (as Alarm)."""
    tracker = RiseTracker(BASELINE_CONFIG)
    return np.array([tracker.update(sign * v) for v in values])


class TeamDetector:
    """Harness protocol: TeamDetector(scan_info); step(y, trace, retrace)."""

    def __init__(self, scan_info, params=None):
        self.pitch = float(scan_info["pixel_size_nm"])
        params = params or load_params()
        self.alarm = Alarm(params)
        # Eryn's extra alarm terms (tools/sim_alarm_extras.py): E = max(E_v1, w_t4c * T4c, w_t7 * T7)
        self.w_t4c = float(params.get("w_t4c", 0.0)); self.w_t7 = float(params.get("w_t7", 0.0))
        self.t4c = T4cStream(self.pitch) if self.w_t4c > 0 else None
        self.t7 = T7Stream(self.pitch) if self.w_t7 > 0 else None
        self.w_t11 = float(params.get("w_t11", 0.0))
        self.t11 = T11Stream(self.pitch) if self.w_t11 > 0 else None
        self.n_lines = int(scan_info.get("n_lines", 1024))
        self.clf = get_classifier()
        self.trace = self.retrace = None          # allocated on the first step
        self.F = np.zeros((self.n_lines, len(FEATURE_NAMES)), dtype=np.float64)
        self.alarm_line = None

    def step(self, y, row_trace, row_retrace):
        feats = line_features(row_trace, row_retrace, self.pitch)
        if y < self.n_lines:                      # store rows and features (lines 0..y)
            if self.trace is None:
                self.trace = np.empty((self.n_lines, len(row_trace)), dtype=row_trace.dtype)
                self.retrace = np.empty((self.n_lines, len(row_retrace)), dtype=row_retrace.dtype)
            self.trace[y] = row_trace
            self.retrace[y] = row_retrace
            self.F[y] = feats
        p_deg = self.alarm.update(feats)
        if self.t11 is not None and y == REF_LINES - 1:   # sample type from lines 0-96 (causal)
            stype = sample_type(averaged(self.trace[:REF_LINES], self.retrace[:REF_LINES]), self.pitch)
            if stype not in T11_TYPES:
                self.t11 = None
        if self.t4c is not None or self.t7 is not None or self.t11 is not None:
            e = self.alarm.evidence
            if self.t4c is not None:
                v = self.t4c.update(row_trace, row_retrace)
                if np.isfinite(v) and v > 0:
                    e = max(e, self.w_t4c * v)
            if self.t7 is not None:
                v = self.t7.update(row_trace, row_retrace)
                if np.isfinite(v) and v > 0:
                    e = max(e, self.w_t7 * v)
            if self.t11 is not None:
                v = self.t11.update(row_trace, row_retrace)
                if np.isfinite(v) and v > 1:
                    e = max(e, self.w_t11 * (v - 1.0))
            p_deg = 0.0 if y < FIRST_ALARM_LINE else e / (e + 1.0)
        if self.clf is not None and self.alarm_line is None and p_deg >= self.clf.alarm_tau:
            self.alarm_line = y
        probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
        probs[0] = 1.0 - p_deg
        if y == self.n_lines - 1 and self.clf is not None and self.alarm_line is not None:
            named = self._classify(y, p_deg)
            if named is not None:
                probs = named
        return p_deg, probs

    def _classify(self, y, p_deg):
        """Last line only: class_probs from the classifier, or None on any failure."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # empty slices are expected
                fp = fingerprint_v3(self.trace[:y + 1], self.retrace[:y + 1], self.F[:y + 1],
                                    self.pitch, self.alarm_line)
                q = np.asarray(self.clf.predict_proba(fp), dtype=np.float64)
            if q.shape != (N_CLASSES - 1,) or not np.all(np.isfinite(q)):
                return None
            q = np.clip(q, 0.0, None)
            scale = p_deg if p_deg > 0 else 1e-12
            probs = np.empty(N_CLASSES, dtype=np.float64)
            probs[0] = 1.0 - p_deg
            probs[1:] = scale * q
            return probs
        except Exception:
            return None
