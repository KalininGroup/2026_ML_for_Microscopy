"""Line-by-line harness: feeds one scan to a detector and audits causality.

Detector protocol (SPEC_challenge_3_10.md section 4):

    detector = factory(scan_info)                    # a fresh one per scan
    p_deg, class_probs = detector.step(y, row_trace, row_retrace)   # y = 0, 1, ...
    outputs = detector.finalize()                    # optional, after the last line

p_deg is a probability; class_probs holds five probabilities summing to one
(classes 0-4 of NOTATION.md). finalize may return None or a dict with
"tip_radius_per_line" (n_lines,) and/or "surface" (n_lines, n_columns) in nm.
Reconstruction runs after the scan and may use every line the detector kept.

Two layers enforce causal access at this level:

1. Isolation. The detector receives each line as a fresh read-only copy.
   Nothing it is handed refers to the full image.
2. Intervention audit. The scan is replayed up to a cut line with every later
   line replaced by a decoy. A causal, deterministic detector must reproduce
   its earlier outputs bit for bit; any difference is a CausalityError.

The audit therefore requires deterministic detectors (fix your seeds). It
cannot stop a detector from opening the scan file itself; that is the job of
the gated container of T-009b.
"""

import numpy as np

N_CLASSES = 5
PUBLIC_FIELDS = ("scan_id", "pixel_size_nm", "fov_nm", "nominal_R0_nm",
                 "nominal_alpha_deg", "sample_source", "sample_category")


class ProtocolError(Exception):
    """A detector returned something outside the protocol."""


class CausalityError(Exception):
    """A detector output depended on a line it had not been given yet."""


def public_info(entry, shape):
    """The scan description a detector may see: no label, seed or truth."""
    info = {key: entry[key] for key in PUBLIC_FIELDS if key in entry}
    info["n_lines"], info["n_columns"] = int(shape[0]), int(shape[1])
    return info


class LineStream:
    """Hands out the lines of one scan strictly in order, once each.

    leak=True is the deliberate break (D-002): lines become views into the
    full image, so a detector can reach later lines through `.base`.
    """

    def __init__(self, trace, retrace, *, leak=False):
        trace = np.array(trace, dtype=np.float32)
        retrace = np.array(retrace, dtype=np.float32)
        if trace.ndim != 2 or trace.shape != retrace.shape or trace.size == 0:
            raise ValueError("trace and retrace must share one nonempty 2D shape")
        if not (np.isfinite(trace).all() and np.isfinite(retrace).all()):
            raise ValueError("scan heights must be finite")
        self._trace, self._retrace, self._leak = trace, retrace, bool(leak)
        self._next = 0
        self.shape = trace.shape

    def next_line(self):
        """Return (y, row_trace, row_retrace) for the next line."""
        y = self._next
        if y >= self.shape[0]:
            raise IndexError("the scan has no more lines")
        self._next += 1
        if self._leak:
            return y, self._trace[y], self._retrace[y]
        rows = self._trace[y].copy(), self._retrace[y].copy()
        for row in rows:
            row.flags.writeable = False
        return (y, *rows)


def _checked_step(result, y):
    try:
        p_deg, class_probs = result
        p_deg = float(p_deg)
        class_probs = np.array(class_probs, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ProtocolError(f"line {y}: step must return (p_deg, class_probs)") from error
    if not 0.0 <= p_deg <= 1.0:  # also rejects nan
        raise ProtocolError(f"line {y}: p_deg = {p_deg!r} is not a probability")
    if (class_probs.shape != (N_CLASSES,) or not np.isfinite(class_probs).all()
            or class_probs.min() < 0 or abs(class_probs.sum() - 1.0) > 1e-6):
        raise ProtocolError(f"line {y}: class_probs must be {N_CLASSES} probabilities "
                            "summing to 1")
    return p_deg, class_probs


def _checked_outputs(outputs, shape):
    if outputs is None:
        return {}
    if not isinstance(outputs, dict):
        raise ProtocolError("finalize must return None or a dict")
    checked = {}
    for key, wanted in (("tip_radius_per_line", (shape[0],)), ("surface", tuple(shape))):
        if outputs.get(key) is None:
            continue
        value = np.array(outputs[key], dtype=np.float32)
        if value.shape != wanted or not np.isfinite(value).all():
            raise ProtocolError(f"{key} must be finite with shape {wanted}")
        if key == "tip_radius_per_line" and value.min() <= 0:
            raise ProtocolError("tip_radius_per_line must be positive")
        checked[key] = value
    return checked


def run_scan(factory, trace, retrace, info, *, stop_after=None, leak=False):
    """Stream one scan; return p_deg (n,), class_probs (n, 5) and outputs.

    stop_after=k ends after line k without calling finalize (audit replays).
    """
    stream = LineStream(trace, retrace, leak=leak)
    last = stream.shape[0] - 1 if stop_after is None else int(stop_after)
    detector = factory(dict(info))
    p_deg = np.empty(last + 1, dtype=np.float64)
    class_probs = np.empty((last + 1, N_CLASSES), dtype=np.float64)
    for _ in range(last + 1):
        y, row_trace, row_retrace = stream.next_line()
        p_deg[y], class_probs[y] = _checked_step(
            detector.step(y, row_trace, row_retrace), y)
    outputs = {}
    if stop_after is None and hasattr(detector, "finalize"):
        outputs = _checked_outputs(detector.finalize(), stream.shape)
    return {"p_deg": p_deg, "class_probs": class_probs, "outputs": outputs}


def decoy_after(trace, retrace, cut, seed):
    """Copies of both channels with every line after `cut` replaced.

    The replacement is the later part of the scan upside down and mirrored,
    shifted in height and with fresh noise, so it differs from the original on
    every line while keeping a similar range.
    """
    rng = np.random.default_rng([int(seed), int(cut)])
    out = []
    for channel in (trace, retrace):
        channel = np.array(channel, dtype=np.float32)
        tail = channel[cut + 1:][::-1, ::-1].astype(np.float64)
        scale = float(np.std(channel)) + 1.0
        tail = tail + scale * (1.0 + rng.standard_normal(tail.shape))
        channel[cut + 1:] = tail.astype(np.float32)
        out.append(channel)
    return out


def audit_causality(factory, trace, retrace, info, reference, cuts, *, seed=0, leak=False):
    """Replay the scan to each cut with decoy lines after it.

    `reference` is the run_scan result on the untouched scan. Raises
    ProtocolError if the detector is not deterministic and CausalityError if
    an output up to a cut changes when only later lines change.
    """
    name = info.get("scan_id", "scan")
    for cut in cuts:
        cut = int(cut)
        if not 0 <= cut < np.shape(trace)[0] - 1:
            raise ValueError("a cut must leave at least one later line")
        want = reference["p_deg"][:cut + 1], reference["class_probs"][:cut + 1]
        same = run_scan(factory, trace, retrace, info, stop_after=cut, leak=leak)
        if not (np.array_equal(same["p_deg"], want[0])
                and np.array_equal(same["class_probs"], want[1])):
            raise ProtocolError(f"{name}: detector is not deterministic; "
                                "the causality audit needs repeatable outputs")
        decoy = decoy_after(trace, retrace, cut, seed)
        got = run_scan(factory, *decoy, info, stop_after=cut, leak=leak)
        changed = np.flatnonzero((got["p_deg"] != want[0])
                                 | (got["class_probs"] != want[1]).any(axis=1))
        if changed.size:
            raise CausalityError(
                f"{name}: output at line {int(changed[0])} changed when only lines "
                f"after {cut} were replaced; the detector used future lines")
