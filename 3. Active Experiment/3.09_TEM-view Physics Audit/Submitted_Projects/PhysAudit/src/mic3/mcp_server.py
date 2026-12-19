"""stdio MCP server: the `temview-audit` tools an autonomous agent uses to audit TEM-view.

Workflow enforced by the tools (the Literature-First Hypothesis Gate):
  1. query Valency MCP for the governing equation, 2. ``register_hypothesis`` (citation + passage + equation +
  observable/unit + frozen prediction + tolerance + convention & sampling controls), 3. ``run_audit_sweep`` (refused
  without step 2), 4. ``run_abtem_oracle`` for an independent multislice reference, 5. ``emit_finding_report``.

Run: ``.venv/bin/python -m mic3.mcp_server`` (stdio). Paths are relative to the repo root (cwd is set to it).
"""

from __future__ import annotations

import json
import os
import traceback
import sys
from contextlib import redirect_stdout
from typing import Any

from mcp.server.mcpserver import MCPServer

from mic3.audit import expr as E
from mic3.audit.hypothesis import GateError, Registry
from mic3.audit.measures import catalogue
from mic3.audit.report import emit_finding_report as _emit
from mic3.audit.runner import SweepRunner
from mic3.instrument.abtem_oracle import run_oracle
from mic3.instrument.client import Instrument
from mic3.instrument.paths import REPO_ROOT
from mic3.provenance import ProvenanceRecord, log_provenance

INSTRUCTIONS = __doc__

server = MCPServer(name="temview-audit", instructions=INSTRUCTIONS, version="0.2.0")
_state: dict[str, Any] = {}


def _instrument() -> Instrument:
    if "inst" not in _state:
        with redirect_stdout(sys.stderr):
            _state["inst"] = Instrument()
    return _state["inst"]


def _registry() -> Registry:
    return _state.setdefault("reg", Registry())


def _compact(res) -> dict[str, Any]:
    d = res.to_dict() if hasattr(res, "to_dict") else res
    h = _registry().load(d["hypothesis_id"])
    keys = list(h.sweep.grid)
    return {
        "hypothesis_id": d["hypothesis_id"], "sweep_id": d["sweep_id"], "source": d["source"],
        "verdict": d["verdict"], "n_valid": d["n_valid"], "n_pass": d["n_pass"], "unit": d["unit"],
        "summary": d["summary"],
        "points": [{"index": p["index"], **{k: p["config"].get(k) for k in keys}, "predicted": p["predicted"],
                    "measured": p["measured"], "uncertainty": p["uncertainty"], "rel_residual": p["rel_residual"],
                    "passed": p["passed"], "excluded": p["excluded"], "k_feature": p["k_feature"]}
                   for p in d["points"]],
    }


def _guard(fn):
    def wrapped(*a, **k):
        try:
            return fn(*a, **k)
        except GateError as e:
            return {"error": "GATE_REFUSED", "detail": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"error": type(e).__name__, "detail": str(e), "trace": traceback.format_exc()[-1500:]}
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    wrapped.__annotations__ = fn.__annotations__
    wrapped.__wrapped__ = fn
    return wrapped


@server.tool()
def inspect_instrument(section: str = "summary") -> dict:
    """Read-only view of the virtual instrument. section: summary | info | profile | profile_fields | state |
    observables (measure catalogue with units/args) | functions (names usable in prediction expressions) |
    hypotheses (registered)."""
    try:
        if section == "observables":
            return {"observables": catalogue()}
        if section == "functions":
            return {"functions": sorted(E.FUNCTIONS), "variables": "config keys with '.'->'_' (profile_Cc, ab_A1); "
                    "reference config as ref_<key>; plus hypothesis.constants"}
        if section == "hypotheses":
            return {"hypotheses": _registry().list()}
        inst = _instrument()
        if section == "summary":
            info = inst.info()
            return {"modes": info["modes"], "specimens": info["specimens"], "settings": info["settings"],
                    "profile": inst.profile(), "profile_fields": inst.profile_fields()["fields"],
                    "observables": [m["name"] for m in catalogue()]}
        return {section: getattr(inst, section)()}
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__, "detail": str(e)}


@server.tool()
def register_hypothesis(hypothesis: dict) -> dict:
    """Pre-register a falsifiable hypothesis (required before any sweep). Fields: title, domain, claim,
    citation{source:'valency', paper_id, url, title, authors, year, doi}, passage (verbatim), equation,
    observable_unit, sweep{observable, base, grid, zip_grid, reference, observable_args, steps},
    prediction_expression, tolerance{kind: rel|abs|sigma, value, combine}, controls[{kind, statement,
    max_k_over_nyquist?, min_k_times_fov?}] (needs a 'convention' and a nyquist/fov/discretization control),
    constants, supporting_refs. Returns the id and the frozen predictions."""
    try:
        h = _registry().register(hypothesis)
        return {"id": h.id, "content_hash": h.content_hash, "n_points": len(h.predictions),
                "predictions": h.predictions, "gate": "open"}
    except Exception as e:  # noqa: BLE001
        return {"error": "REGISTRATION_REJECTED", "detail": str(e)}


@server.tool()
@_guard
def run_audit_sweep(hypothesis_id: str, point_indices: list[int] | None = None) -> dict:
    """Run the pre-registered sweep on TEM-view (refused unless the hypothesis is registered and unmodified).
    Returns per-point theory vs measurement, sampling exclusions and the verdict."""
    _registry().require(hypothesis_id)
    runner = SweepRunner(_instrument(), _registry())
    return _compact(runner.run(hypothesis_id, point_indices=point_indices))


@server.tool()
@_guard
def run_abtem_oracle(hypothesis_id: str, point_indices: list[int] | None = None, preset: str = "quick",
                     overrides: dict | None = None) -> dict:
    """Run the same pre-registered sweep through abTEM (dynamical multislice built from tem.abtem_request) and
    measure the same observable. overrides deep-merge into the request (e.g. {"run": {...}}) for convergence
    checks. Supported modes: tem, stem, 4d, diff (SAED), cbed."""
    inst = _instrument()
    runner = SweepRunner(inst, _registry())
    fn = lambda cfg: run_oracle(inst, cfg, preset=preset, overrides=overrides)[0]  # noqa: E731
    return _compact(runner.run(hypothesis_id, acquire_fn=fn, source="abtem", point_indices=point_indices))


@server.tool()
@_guard
def emit_finding_report(hypothesis_id: str, title: str, impact: str, suggested_fix: str = "",
                        extra_evidence: str = "", repro_points: list[int] | None = None) -> dict:
    """Write findings/<NN-slug>/{REPORT.md (REPORT_TEMPLATE format), repro.py, figure.png, data.json} from the
    latest TEM-view sweep (+ abTEM sweep if run)."""
    return _emit(_registry(), hypothesis_id, title=title, impact=impact, suggested_fix=suggested_fix,
                 extra_evidence=extra_evidence, repro_points=repro_points)


@server.tool()
def log_literature(question: str, citation: str, passage: str, conditions: str, decision_changed: str,
                   source_url: str = "") -> dict:
    """Record a Valency-retrieved paper that shaped the audit plan without (yet) a hypothesis."""
    p = log_provenance(ProvenanceRecord(question, citation, passage, conditions, decision_changed, source_url))
    return {"logged_to": str(p)}


def main() -> None:
    os.chdir(os.environ.get("MIC3_REPLAY_DIR", REPO_ROOT))
    server.run("stdio")


if __name__ == "__main__":
    main()
