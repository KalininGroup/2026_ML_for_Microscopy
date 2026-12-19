"""Literature-first hypothesis pre-registration and the gate that sweeps must pass.

A hypothesis is immutable once registered: its Valency citation, equation, observable + unit, sweep design,
tolerance, sampling/convention controls **and its numerical predictions** (evaluated at registration time) are
frozen and content-hashed. ``run_audit_sweep`` refuses to acquire anything for an unregistered, invalid or
modified hypothesis.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mic3.audit import expr as E
from mic3.audit.measures import MEASURES
from mic3.provenance import ProvenanceRecord, log_provenance

AUDIT_DIR = Path("results/audit")
SAMPLING_CONTROLS = {"nyquist", "fov", "discretization"}
CONTROL_KINDS = SAMPLING_CONTROLS | {"convention", "saturation", "statistics", "reference", "other"}
DOMAINS = {"optics", "coherence", "contrast", "diffraction", "probe", "ronchigram", "detector", "dose",
           "spectroscopy", "calibration", "knob-state", "other"}


class GateError(PermissionError):
    """Raised when an experiment is attempted without a valid pre-registered hypothesis."""


class HypothesisValidationError(ValueError):
    pass


@dataclass
class Citation:
    source: str  # must be "valency"
    paper_id: str
    url: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str = ""


@dataclass
class Control:
    kind: str
    statement: str
    max_k_over_nyquist: float | None = None  # nyquist: exclude points whose k_feature exceeds this fraction
    min_k_times_fov: float | None = None  # fov: exclude points whose k_feature * FOV is below this


@dataclass
class Sweep:
    observable: str
    base: dict[str, Any]
    grid: dict[str, list[Any]] = field(default_factory=dict)
    zip_grid: bool = False
    reference: dict[str, Any] | None = None  # overrides applied to each point's config for the reference shot
    observable_args: dict[str, Any] = field(default_factory=dict)  # "=expr" strings evaluated per point
    steps: int | None = None

    def points(self) -> list[dict[str, Any]]:
        keys = list(self.grid)
        if not keys:
            combos = [()]
        elif self.zip_grid:
            n = {len(v) for v in self.grid.values()}
            if len(n) != 1:
                raise HypothesisValidationError("zip_grid requires equal-length grid lists")
            combos = list(zip(*self.grid.values()))
        else:
            combos = list(itertools.product(*self.grid.values()))
        return [{**self.base, **dict(zip(keys, c))} for c in combos]

    def reference_config(self, point: dict[str, Any]) -> dict[str, Any] | None:
        return None if self.reference is None else {**point, **self.reference}


@dataclass
class Tolerance:
    kind: str  # "rel" | "abs" | "sigma"
    value: float
    combine: str = "all"  # "all": every valid point must pass; "fraction:<f>": at least f pass


@dataclass
class Hypothesis:
    title: str
    domain: str
    claim: str  # the physical law under test, in words
    citation: Citation
    passage: str  # verbatim supporting passage from the Valency record
    equation: str
    observable_unit: str
    sweep: Sweep
    prediction_expression: str
    tolerance: Tolerance
    controls: list[Control]
    constants: dict[str, Any] = field(default_factory=dict)
    supporting_refs: list[str] = field(default_factory=list)
    author: str = "claude-opus-5-5"
    # filled at registration
    id: str = ""
    registered_at: str = ""
    predictions: list[float] = field(default_factory=list)
    content_hash: str = ""

    # ---- (de)serialisation ----------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Hypothesis":
        d = dict(d)
        d["citation"] = Citation(**d["citation"])
        d["sweep"] = Sweep(**d["sweep"])
        d["tolerance"] = Tolerance(**d["tolerance"])
        d["controls"] = [Control(**c) for c in d["controls"]]
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def frozen_payload(self) -> dict[str, Any]:
        d = self.to_dict()
        for k in ("content_hash",):
            d.pop(k, None)
        return d

    def compute_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.frozen_payload(), sort_keys=True, default=str).encode()).hexdigest()

    # ---- prediction ------------------------------------------------------------------------------------
    def variables(self, point: dict[str, Any]) -> dict[str, Any]:
        v = {E.variable_name(k): val for k, val in point.items() if isinstance(val, (int, float))}
        ref = self.sweep.reference_config(point)
        if ref is not None:
            v.update({"ref_" + E.variable_name(k): val for k, val in ref.items() if isinstance(val, (int, float))})
        v.update(self.constants)
        return v

    def resolved_args(self, point: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, val in self.sweep.observable_args.items():
            out[k] = E.safe_eval(val[1:], self.variables(point)) if isinstance(val, str) and val.startswith("=") else val
        return out

    def predict(self) -> list[float]:
        return [float(E.safe_eval(self.prediction_expression, self.variables(p))) for p in self.sweep.points()]

    # ---- validation ------------------------------------------------------------------------------------
    def validate(self) -> None:
        errs: list[str] = []
        c = self.citation
        if c.source.lower() != "valency":
            errs.append("citation.source must be 'valency' (literature-first gate)")
        if not c.paper_id.strip() or not c.url.strip().startswith("http"):
            errs.append("citation needs the Valency paper_id and its permalink url")
        if not c.title.strip():
            errs.append("citation.title is required")
        if len(self.passage.strip()) < 30:
            errs.append("passage must quote the supporting text from the paper (>= 30 chars)")
        if len(self.equation.strip()) < 3:
            errs.append("equation is required")
        if self.domain not in DOMAINS:
            errs.append(f"domain must be one of {sorted(DOMAINS)}")
        m = MEASURES.get(self.sweep.observable)
        if m is None:
            errs.append(f"unknown observable '{self.sweep.observable}'")
        else:
            if m.unit != "as reported" and m.unit != self.observable_unit:
                errs.append(f"observable_unit '{self.observable_unit}' != measure unit '{m.unit}'")
            if (m.needs_reference) and self.sweep.reference is None:
                errs.append(f"observable '{m.name}' needs sweep.reference overrides")
            missing = [a for a in m.required_args if a not in self.sweep.observable_args]
            if missing:
                errs.append(f"observable '{m.name}' needs observable_args {missing}")
        if not self.observable_unit.strip():
            errs.append("observable_unit is required (physical units)")
        if self.tolerance.kind not in ("rel", "abs", "sigma") or not self.tolerance.value > 0:
            errs.append("tolerance.kind in {rel, abs, sigma} with value > 0")
        if not re.fullmatch(r"all|fraction:(0(\.\d+)?|1(\.0+)?)", self.tolerance.combine):
            errs.append("tolerance.combine must be 'all' or 'fraction:<0..1>'")
        kinds = {ct.kind for ct in self.controls}
        if not kinds <= CONTROL_KINDS:
            errs.append(f"control kinds must be in {sorted(CONTROL_KINDS)}")
        if "convention" not in kinds:
            errs.append("a 'convention' control is required (units, rms vs 1/e, sign conventions, ...)")
        if not kinds & SAMPLING_CONTROLS:
            errs.append("a sampling control is required: one of nyquist / fov / discretization")
        if any(len(ct.statement.strip()) < 10 for ct in self.controls):
            errs.append("every control needs a statement")
        if not self.prediction_expression.strip():
            errs.append("prediction_expression is required")
        try:
            pts = self.sweep.points()
            if not pts:
                errs.append("sweep has no points")
            if len(pts) > 200:
                errs.append("sweep larger than 200 points")
        except HypothesisValidationError as e:
            errs.append(str(e))
        if not errs:
            try:
                preds = self.predict()
                for p in self.sweep.points():
                    self.resolved_args(p)
                if any(x != x for x in preds):
                    errs.append("prediction evaluates to NaN at some point")
            except Exception as e:  # noqa: BLE001
                errs.append(f"prediction/argument evaluation failed: {e}")
        if errs:
            raise HypothesisValidationError("; ".join(errs))


def _slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n]


class Registry:
    """File-backed hypothesis registry (``results/audit/hypotheses/<id>.json``) and the experiment gate."""

    def __init__(self, root: Path | str = AUDIT_DIR, provenance_path: Path | str = Path("provenance/provenance.jsonl")):
        self.root = Path(root)
        self.hdir = self.root / "hypotheses"
        self.provenance_path = Path(provenance_path)

    def register(self, spec: dict[str, Any] | Hypothesis) -> Hypothesis:
        h = spec if isinstance(spec, Hypothesis) else Hypothesis.from_dict(spec)
        h.id, h.registered_at, h.predictions, h.content_hash = "", "", [], ""
        h.validate()
        h.predictions = h.predict()
        design = json.dumps({k: v for k, v in h.frozen_payload().items() if k not in ("registered_at", "id")},
                            sort_keys=True, default=str)
        h.id = f"H-{_slug(h.title, 32)}-{hashlib.sha256(design.encode()).hexdigest()[:8]}"
        path = self.hdir / f"{h.id}.json"
        if path.exists():
            return self.load(h.id)  # identical design already registered: idempotent
        h.registered_at = datetime.now(timezone.utc).isoformat()
        h.content_hash = h.compute_hash()
        self.hdir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(h.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")
        log_provenance(ProvenanceRecord(
            question=f"[{h.id}] {h.claim}",
            citation=f"{h.citation.title} — {', '.join(h.citation.authors[:4])}"
                     + (f" ({h.citation.year})" if h.citation.year else "")
                     + (f", doi:{h.citation.doi}" if h.citation.doi else "") + f" [valency:{h.citation.paper_id}]",
            passage=h.passage,
            conditions=f"observable={h.sweep.observable} [{h.observable_unit}]; base={json.dumps(h.sweep.base)}; "
                       f"grid={json.dumps(h.sweep.grid)}",
            decision_changed=f"Pre-registered prediction {h.prediction_expression} = {h.predictions} with tolerance "
                             f"{h.tolerance.kind}={h.tolerance.value}; equation: {h.equation}",
            source_url=h.citation.url,
        ), self.provenance_path)
        return h

    def load(self, hid: str) -> Hypothesis:
        path = self.hdir / f"{hid}.json"
        if not path.exists():
            raise GateError(f"hypothesis '{hid}' is not registered: call register_hypothesis first")
        return Hypothesis.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def require(self, hid: str) -> Hypothesis:
        """The gate: registered, valid, unmodified, with frozen predictions."""
        h = self.load(hid)
        if not h.content_hash or h.compute_hash() != h.content_hash:
            raise GateError(f"hypothesis '{hid}' was modified after registration (hash mismatch)")
        try:
            h.validate()
        except HypothesisValidationError as e:
            raise GateError(f"hypothesis '{hid}' no longer validates: {e}") from e
        if len(h.predictions) != len(h.sweep.points()):
            raise GateError(f"hypothesis '{hid}' has no frozen predictions")
        return h

    def list(self) -> list[dict[str, Any]]:
        if not self.hdir.exists():
            return []
        out = []
        for p in sorted(self.hdir.glob("H-*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({"id": d["id"], "title": d["title"], "domain": d["domain"],
                        "observable": d["sweep"]["observable"], "registered_at": d["registered_at"]})
        return out
