"""The literature-first gate, hypothesis schema, sweep runner, verdicts, reports, provenance and MCP surface."""

import asyncio
import copy
import json
import py_compile

import pytest

from mic3 import physics as P
from mic3.audit import expr as E
from mic3.audit.hypothesis import GateError, HypothesisValidationError, Registry
from mic3.audit.report import emit_finding_report
from mic3.audit.runner import SweepRunner
from mic3.instrument.synthetic import SyntheticTEM

CITATION = {"source": "valency", "paper_id": "20655146", "url": "https://pubmed.ncbi.nlm.nih.gov/20655146/",
            "title": "Linear versus non-linear structural information limit in HRTEM",
            "authors": ["Van Aert, S", "Chen, J H", "Van Dyck, D"], "year": 2010,
            "doi": "10.1016/j.ultramic.2010.07.001"}


def thon_spec(**kw):
    spec = {
        "title": "First Thon zero follows the CTF",
        "domain": "optics",
        "claim": "The first zero of the phase-contrast transfer function sits where chi(k) = -pi.",
        "citation": CITATION,
        "passage": "the information limit ... is limited due to partial temporal coherence; diffractogram",
        "equation": r"\chi(k)=\pi\lambda\Delta f k^2+\tfrac{\pi}{2}C_s\lambda^3k^4",
        "observable_unit": "1/Å",
        "sweep": {"observable": "thon_zero_k", "base": {"mode": "tem", "kV": 200, "fov_nm": 25},
                  "grid": {"defocus_nm": [-60, -100, -150]},
                  "observable_args": {"n": 1, "k_min": 0.05, "k_max": 0.7}},
        "prediction_expression": "ctf_zero_k(1, defocus_nm * 10, 1.2e7, kV)",
        "tolerance": {"kind": "rel", "value": 0.03},
        "controls": [{"kind": "convention", "statement": "defocus negative = underfocus; Cs in Å; k in 1/Å"},
                     {"kind": "nyquist", "statement": "zero must lie below 0.8 Nyquist", "max_k_over_nyquist": 0.8}],
    }
    spec.update(kw)
    return spec


@pytest.fixture
def reg(tmp_path):
    return Registry(tmp_path / "audit", provenance_path=tmp_path / "prov.jsonl")


def test_gate_refuses_unregistered(reg):
    runner = SweepRunner(SyntheticTEM(n=256), reg, raw_dir=None)
    with pytest.raises(GateError, match="not registered"):
        runner.run("H-does-not-exist")


@pytest.mark.parametrize("mutate, msg", [
    (lambda s: s["citation"].update(source="memory"), "valency"),
    (lambda s: s["citation"].update(url=""), "permalink"),
    (lambda s: s.update(passage="short"), "passage"),
    (lambda s: s.update(controls=[c for c in s["controls"] if c["kind"] != "convention"]), "convention"),
    (lambda s: s.update(controls=[c for c in s["controls"] if c["kind"] != "nyquist"]), "sampling control"),
    (lambda s: s.update(observable_unit="nm"), "observable_unit"),
    (lambda s: s.update(prediction_expression="__import__('os').system('true')"), "prediction"),
    (lambda s: s["sweep"]["observable_args"].pop("k_max"), "observable_args"),
])
def test_registration_rejects_ungrounded_or_uncontrolled(reg, mutate, msg):
    s = copy.deepcopy(thon_spec())
    mutate(s)
    with pytest.raises(HypothesisValidationError, match=msg):
        reg.register(s)


def test_registration_freezes_predictions_and_logs_provenance(reg, tmp_path):
    h = reg.register(thon_spec())
    lam = P.wavelength_A(200)
    assert h.predictions[1] == pytest.approx(P.ctf_zeros(-1000, 1.2e7, lam, 1.0)[0])
    assert reg.register(thon_spec()).id == h.id  # idempotent
    rec = [json.loads(l) for l in (tmp_path / "prov.jsonl").read_text().splitlines()]
    assert len(rec) == 1 and h.id in rec[0]["question"] and rec[0]["source_url"] == CITATION["url"]


def test_tampering_after_registration_closes_gate(reg):
    h = reg.register(thon_spec())
    p = reg.hdir / f"{h.id}.json"
    d = json.loads(p.read_text())
    d["tolerance"]["value"] = 0.5  # loosen tolerance post hoc
    p.write_text(json.dumps(d))
    with pytest.raises(GateError, match="modified"):
        SweepRunner(SyntheticTEM(n=256), reg, raw_dir=None).run(h.id)


def test_sweep_consistent_on_correct_twin_and_discrepant_on_buggy_twin(reg):
    h = reg.register(thon_spec())
    ok = SweepRunner(SyntheticTEM(n=512), reg, raw_dir=None).run(h.id)
    assert ok.verdict == "consistent", [(p.measured, p.predicted, p.excluded) for p in ok.points]
    bad = SweepRunner(SyntheticTEM(n=512, bugs={"cs_scale": 2.0}), reg, raw_dir=None).run(h.id)
    assert bad.verdict == "discrepant"


def test_nyquist_control_excludes_instead_of_false_positive(reg):
    # FOV 60 nm on 256 px -> Nyquist 0.21 1/Å: the first zero at df=-60 nm (~0.26 1/Å) is unresolvable.
    spec = thon_spec()
    spec["sweep"]["base"]["fov_nm"] = 60
    spec["sweep"]["grid"] = {"defocus_nm": [-60]}
    spec["sweep"]["observable_args"]["k_max"] = 2.0
    h = reg.register(spec)
    res = SweepRunner(SyntheticTEM(n=256), reg, raw_dir=None).run(h.id)
    assert res.verdict == "inconclusive"
    assert res.points[0].excluded


def test_envelope_hypothesis_with_reference(reg):
    spec = thon_spec(
        title="Temporal envelope follows rms focal spread",
        domain="coherence",
        observable_unit="Å^2",
        prediction_expression="focal_spread_A(profile_Cc, 0.7, kV, 1e-6, 5e-7)**2 - "
                              "focal_spread_A(ref_profile_Cc, 0.7, kV, 1e-6, 5e-7)**2",
        sweep={"observable": "envelope_delta_sq_diff",
               "base": {"mode": "tem", "kV": 200, "fov_nm": 15, "defocus_nm": -60, "profile.convTEM": 0.005},
               "grid": {"profile.Cc": [1.5, 3.0]}, "reference": {"profile.Cc": 0.5},
               "observable_args": {"k_min": 0.15, "k_max": 0.9, "kV": "=kV"}},
        tolerance={"kind": "rel", "value": 0.08},
    )
    h = reg.register(spec)
    assert SweepRunner(SyntheticTEM(n=512), reg, raw_dir=None).run(h.id).verdict == "consistent"
    bug = SweepRunner(SyntheticTEM(n=512, bugs={"focal_spread_scale": 1.4142}), reg, raw_dir=None).run(h.id)
    assert bug.verdict == "discrepant"


def test_safe_eval_blocks_attribute_access():
    with pytest.raises(E.ExpressionError):
        E.safe_eval("(1).__class__", {})
    with pytest.raises(E.ExpressionError):
        E.safe_eval("open('x')", {})
    assert E.safe_eval("sqrt(x) * 2", {"x": 4.0}) == 4.0


def test_emit_report_writes_template_repro_and_figure(reg, tmp_path):
    h = reg.register(thon_spec())
    SweepRunner(SyntheticTEM(n=512, bugs={"cs_scale": 2.0}), reg, raw_dir=None).run(h.id)
    out = emit_finding_report(reg, h.id, title="Thon zeros off", impact="Defocus fits biased.",
                              out_dir=tmp_path / "findings")
    md = open(out["report"]).read()
    for section in ("# Finding:", "## Reproduce", "## What should happen", "## How much it matters",
                    "## Suggested fix"):
        assert section in md
    assert "DISCREPANT" in md and CITATION["url"] in md
    py_compile.compile(out["repro"], doraise=True)
    assert open(out["figure"], "rb").read(4) == b"\x89PNG"


def test_mcp_server_exposes_audit_tools():
    from mic3.mcp_server import server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"inspect_instrument", "register_hypothesis", "run_audit_sweep", "run_abtem_oracle",
            "emit_finding_report"} <= names
