# Author: William W. Hyatt II

"""Save the original measurements and predictions for manual review."""

import csv
import gzip
import hashlib
from io import StringIO
import json
from numbers import Integral

from .routing import classify


INLINE_LIMIT = 5000
PAGE_SIZE = 256


def _record(row):
    """Check that the curve and contact point match the prediction in the CSV."""
    trace = row["trace_id"]
    if not isinstance(trace, Integral) or isinstance(trace, bool) or not 1 <= trace < 2**53:
        raise ValueError("Each trace_id must be a positive JavaScript-safe integer")
    picks = {key: row[key] for key in ("xgb", "cnn", "pretrained", "adaptive_point")}
    force = list(map(float, row["force"]))
    axis = None if row["x"] is None else list(map(float, row["x"]))
    if len(force) != 306 or (axis is not None and len(axis) != len(force)):
        raise ValueError("Each report curve requires 306 samples")
    if not all(isinstance(p, Integral) and not isinstance(p, bool) and 1 <= p <= len(force)
               for p in picks.values()):
        raise ValueError("Contact positions must be integers in 1..306")
    picks = {key: int(p) for key, p in picks.items()}
    method = {"xgb": "xgb", "adaptive": "adaptive_point"}.get(row["method"])
    if not method or picks[method] != row["predicted_point"]:
        raise ValueError("Reported contact does not match the selected method")
    gap = abs(picks["xgb"] - picks["pretrained"])
    policy = row.get("review_policy", "standard")
    width = row.get("xgb_width")
    if policy == "strict" or width is not None:
        if not isinstance(width, Integral) or isinstance(width, bool) or not 0 <= width <= 305:
            raise ValueError("XGBoost width must be an integer in 0..305 for a 306-sample trace")
        width = int(width)
    review, reason = classify(gap, width, policy)
    if gap != row["gap_samples"] or bool(row["review"]) != review or row.get("review_reason", reason) != reason:
        raise ValueError("Inconsistent model gap, review flag or review reason")
    prediction = row.get("prediction")
    if prediction is None:
        idx = picks[method] - 1
        prediction = dict(trace_id=trace, curve_id=row["curve_id"], method=row["method"],
                          predicted_point=picks[method], predicted_force_nN=force[idx],
                          predicted_x_nm="" if axis is None else axis[idx], review=review,
                          review_policy=policy, review_reason=reason, gap_samples=gap,
                          xgb_width="" if width is None else width, **picks)
    prediction = {k: str(v) for k, v in prediction.items()}
    if (prediction.get("trace_id") != str(trace) or prediction.get("curve_id") != str(row["curve_id"])
            or prediction.get("predicted_point") != str(picks[method])):
        raise ValueError("Prediction CSV and displayed trace must refer to the same curve and contact")
    return dict(trace_id=int(trace), curve_id=str(row["curve_id"]), prediction=prediction,
                force=force, x=axis, method=method, review=review, gap_samples=gap, xgb_width=width,
                review_policy=policy, review_reason=reason, **picks)


class ReportWriter:
    """Keep small scans in the viewer and store larger scans in a separate file."""

    def __init__(self, path, streams, cleanup):
        """Set up the files and counters for a new review."""
        self.path = path.with_name(path.name + ".afmdata")
        self.streams = streams
        self.cleanup = cleanup
        self.sidecar = None
        self.pending = []
        self.pages = []
        self.count = 0

    def add_batch(self, table, force, axis):
        """Match each prediction to its force and displacement data as the curves come in."""
        text = table.to_csv(index=False, lineterminator="\r\n")
        cells = csv.DictReader(StringIO(text, newline=""))
        for i, (row, prediction) in enumerate(zip(table.to_dict("records"), cells, strict=True)):
            self.count += 1
            if row["trace_id"] != self.count:
                raise ValueError("Report traces must be contiguous in prediction order")
            row.update(prediction=prediction, force=force[i], x=None if axis is None else axis[i])
            self.pending.append(row)
            if self.sidecar is None and self.count > INLINE_LIMIT:
                self.sidecar = self.streams.enter_context(self.path.open("xb"))
                self.cleanup.callback(self.path.unlink, missing_ok=True)
            if self.sidecar is not None:
                while len(self.pending) >= PAGE_SIZE:
                    self._flush_page()

    def _flush_page(self):
        """Compress the next group of curves and record where to find it in the file."""
        records = [_record(row) for row in self.pending[:PAGE_SIZE]]
        del self.pending[:PAGE_SIZE]
        data = json.dumps(records, allow_nan=False, separators=(",", ":")).encode("utf-8")
        block = gzip.compress(data, compresslevel=1, mtime=0)
        self.pages.append(dict(offset=self.sidecar.tell(), size=len(block), count=len(records),
                               sha256=hashlib.sha256(block).hexdigest(),
                               flagged=sum(r["review"] for r in records)))
        self.sidecar.write(block)

    def finish(self, stream):
        """Write the review page once all curves have been processed."""
        from .review import write_paged_report, write_report

        if self.sidecar is None:
            write_report(stream, self.pending)
        else:
            if self.pending:
                self._flush_page()
            write_paged_report(stream, self.pages, self.path.name)
