"""Automated compliance audit against the official challenge rules.

The rules audited here are the ones stated in the official statement of
``titan_column_L1`` (MLM3_Challenges):

1. The column is only touched through the *free-lens-control* calls:
   ``info``, ``elements``, ``nominal``, ``hidden_parameters``, ``set_lens``,
   ``set_deflector``, ``set_specimen``, ``set_ht_offset``, ``reset``,
   ``acquire`` and ``state``.
2. The hidden state is never read.  ``truth()`` exists only for practice seeds
   (``seed < 1000``) and is never used by the production pipeline.
3. The acquisition plan stays inside the planned budget of 3000 acquisitions
   per seed.
4. The submission follows the official JSON schema
   (``team``, ``level``, ``seed``, ``acquisitions``, ``estimates``,
   ``identifiability``; every hidden parameter as ``[value, 1-sigma]``).

Every check here is static or uses only practice seeds, so the suite itself
never touches the hidden state of an evaluation seed.
"""
from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"

# The only module in the project root that is not production code: the
# practice-only validator.
PRACTICE_ONLY = {"validate.py"}


def _production_modules() -> list[str]:
    """Every module in the project root is production code.

    The list is computed, not written down, so that a module added later (a
    new estimator, a global search, an adaptive design) is audited
    automatically instead of slipping outside the checks.
    """
    return sorted(p.name for p in ROOT.glob("*.py") if p.name not in PRACTICE_ONLY)


PRODUCTION = _production_modules()

# Public free-lens-control calls of the official harness.
PUBLIC_CALLS = {
    "info", "elements", "nominal", "hidden_parameters", "set_lens",
    "set_deflector", "set_specimen", "set_ht_offset", "reset", "acquire",
    "state",
}

# Internal attributes of the oracle that the rules forbid touching.
FORBIDDEN_ATTRIBUTES = {
    "truth", "truth_values", "_truth_values", "_apply_static",
    "_apply_commands", "_cache", "_retract", "_public", "_nominal_scope",
    "_paraxial_map",
}

# Attributes of the organisers' own NominalModel helper
# (mlm3.column_oracle.identifiability) that are part of its public surface.
HELPER_ATTRIBUTES = {"base", "set_params", "observables", "reset", "set_lens",
                     "set_deflector", "public_nominal", "hidden_parameters"}


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def _python_files() -> list[Path]:
    files = list(ROOT.glob("*.py"))
    files += list(ROOT.glob("tests/*.py"))
    files += list(RESEARCH.glob("*.py"))
    files += list(ROOT.glob("scripts/*.py"))
    return sorted(files)


def _truth_calls(path: Path) -> list[ast.Call]:
    return [node for node in ast.walk(_parse(path))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "truth"]


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


# ------------------------------------------------------- coverage of the audit


def test_the_audit_covers_every_module_of_the_project():
    """No module may exist outside the audited surface."""
    on_disk = {p.name for p in ROOT.glob("*.py")}
    assert on_disk == set(PRODUCTION) | PRACTICE_ONLY, \
        f"modules fuera de la auditoria: {on_disk - set(PRODUCTION) - PRACTICE_ONLY}"
    assert {"acquire.py", "design.py", "measure.py", "calibrate.py", "fit.py",
            "submit.py"} <= set(PRODUCTION)
    assert len(PRODUCTION) >= 7


def test_the_production_chain_never_reaches_the_truth():
    """``run_pipeline.sh`` must not invoke the validator or the prototypes."""
    script = (ROOT / "run_pipeline.sh").read_text()
    invoked = re.findall(r"python\s+([\w./-]+\.py)", script)
    assert invoked, "no production script found in run_pipeline.sh"
    for name in invoked:
        assert name not in PRACTICE_ONLY, f"run_pipeline.sh invokes {name}"
        assert not name.startswith("research/"), f"run_pipeline.sh invokes {name}"
        assert Path(name).parent == Path("."), f"run_pipeline.sh invokes {name}"


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_never_imports_research_code(name: str):
    imported = _imported_modules(ROOT / name)
    offenders = sorted(module for module in imported
                       if module.startswith("research")
                       or module.startswith("proto_")
                       or module in PRACTICE_ONLY)
    assert not offenders, f"{name} imports practice-only code: {offenders}"


# ------------------------------------------------------------------ rule 2

@pytest.mark.parametrize("name", PRODUCTION)
def test_production_never_reads_the_hidden_truth(name: str):
    calls = _truth_calls(ROOT / name)
    assert not calls, f"{name} calls truth(): the production pipeline must not read hidden state"


def test_truth_is_confined_to_practice_tools():
    """``truth()`` may only appear in validate.py, research scripts and this audit."""
    allowed = {ROOT / "validate.py", Path(__file__).resolve()}
    offenders = [str(path.relative_to(ROOT)) for path in _python_files()
                 if path not in allowed and RESEARCH not in path.parents
                 and _truth_calls(path)]
    assert not offenders, f"truth() outside the practice tools: {offenders}"


@pytest.mark.parametrize("name", PRODUCTION)
def test_production_never_imports_validate(name: str):
    tree = _parse(ROOT / name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name != "validate" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module != "validate"


def test_validate_refuses_evaluation_seeds(tmp_path):
    """The practice validator must reject seeds >= 1000 before touching truth."""
    import validate

    document = {
        "parameters": ["diffraction_lens.gain"],
        "theta": [1.0],
        "prior_sigma": [0.05],
        "level": "L1",
        "seed": 1234,
    }
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(document))
    with pytest.raises(SystemExit):
        validate.main([str(path)])
    with pytest.raises(SystemExit):
        validate.main([str(path), "--seed", "1000"])


# ------------------------------------------------------------------ rule 1

@pytest.mark.parametrize("name", ("acquire.py", "design.py"))
def test_only_public_oracle_calls_are_used(name: str):
    """Every call made on the column object belongs to the public API."""
    from mlm3.column_oracle.client import ColumnClient

    implemented = {n for n, _ in inspect.getmembers(ColumnClient, predicate=inspect.isfunction)
                   if not n.startswith("_")} - {"call"}
    assert PUBLIC_CALLS <= implemented, "the official client does not offer the expected calls"

    used = set()
    for node in ast.walk(_parse(ROOT / name)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "column"):
            used.add(node.func.attr)
    assert used, f"{name} does not seem to drive the column any more"
    assert used <= PUBLIC_CALLS, f"{name} uses calls outside the public API: {sorted(used - PUBLIC_CALLS)}"


@pytest.mark.parametrize("name", PRODUCTION)
def test_no_internal_oracle_attributes_are_touched(name: str):
    offenders = sorted({node.attr for node in ast.walk(_parse(ROOT / name))
                        if isinstance(node, ast.Attribute)
                        and node.attr in FORBIDDEN_ATTRIBUTES})
    assert not offenders, f"{name} touches internal oracle attributes: {offenders}"


@pytest.mark.parametrize("name", ("calibrate.py", "fit.py"))
def test_the_model_is_the_official_nominal_helper(name: str):
    """The forward model must be the organisers' NominalModel, never the hidden column."""
    tree = _parse(ROOT / name)
    sources = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            sources.add(node.module)
        if isinstance(node, ast.Import):
            sources.update(alias.name for alias in node.names)
    assert any(src.startswith("mlm3.column_oracle.identifiability") for src in sources), \
        f"{name} does not import NominalModel from the official identifiability helper"
    assert not any(src.endswith("column_oracle.oracle") for src in sources), \
        f"{name} imports the oracle's internal module"


def test_the_forward_model_is_the_public_nominal_design():
    """The forward model used by the pipeline must carry no hidden deviation."""
    from mlm3.column_oracle.identifiability import NominalModel

    model = NominalModel("L1")
    assert model.seed == 0, "the nominal helper must not be bound to a challenge seed"
    assert model.base, "the nominal helper must expose the public nominal values"
    for element, parameters in model.public_nominal.items():
        for key, value in parameters.items():
            if (element, key) in model.base:
                assert model.base[(element, key)] == pytest.approx(value)


# ------------------------------------------------------------------ rule 3

@pytest.mark.parametrize("level", ("L1", "L2", "L3"))
def test_plans_fit_in_the_official_budget(level: str):
    import design

    for rich in (True, False):
        for specimen_out in (False, True):
            for ht_probe in (False, True):
                plan = design.build_plan(level, rich=rich, specimen_out=specimen_out,
                                         ht_probe=ht_probe,
                                         hysteresis_pairs=(level == "L3"))
                assert plan["n_acquisitions"] <= 3000, \
                    f"{level} plan needs {plan['n_acquisitions']} acquisitions (budget 3000)"


def test_reference_design_matches_the_official_one():
    """The 37-setting design must be the organisers' own, not a copy."""
    import design
    from mlm3.column_oracle.identifiability import default_design

    assert design.reference_design("L1", rich=True) == default_design("L1", rich=True)
    assert len(design.reference_design("L1", rich=True)) == 37


# ------------------------------------------------------------------ rule 4

def test_archived_submission_follows_the_official_schema():
    from mlm3.column_oracle import ColumnOracle

    submission = json.loads((ROOT / "artifacts" / "submission_L1_seed3.json").read_text())
    assert set(submission) == {"team", "level", "seed", "acquisitions",
                                "estimates", "identifiability"}
    assert submission["level"] == "L1"
    assert submission["seed"] == 3
    assert isinstance(submission["acquisitions"], int)

    hidden = ColumnOracle("L1", 3).hidden_parameters()      # public call
    assert sum(len(v) for v in hidden.values()) == 18
    for element, parameters in hidden.items():
        for key in parameters:
            entry = submission["estimates"][element][key]
            assert isinstance(entry, list) and len(entry) == 2
            assert all(isinstance(v, (int, float)) for v in entry)
            assert entry[1] >= 0.0
            assert submission["identifiability"][f"{element}.{key}"] in {"well", "coarse", "not"}


def test_archived_submission_scores_with_the_official_scorer():
    """Regression guard: the archived practice submission must keep its score."""
    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.score import score

    submission = json.loads((ROOT / "artifacts" / "submission_L1_seed3.json").read_text())
    oracle = ColumnOracle("L1", 3)
    result = score(submission, oracle.truth(), oracle.public_nominal)   # practice seed 3
    assert result["total"] == pytest.approx(0.538, abs=0.01)
    assert result["accuracy"] > 0.5
    assert result["interval"] > 0.5


# ------------------------------------------------------- official harness

def test_the_official_harness_is_the_same_oracle():
    """``mlm3.column_oracle`` must be the official re-export of EDMORE's twin."""
    import mlm3.column_oracle.oracle as official
    import tem_twin3.column_oracle.oracle as twin

    assert official.ColumnOracle is twin.ColumnOracle
    assert official.NOMINAL_COLUMN == twin.NOMINAL_COLUMN


def test_server_identity_comes_from_the_server(tmp_path):
    """Against the evaluation server the seed is read back from ``info()``."""
    import acquire
    from design import build_plan

    class FakeServer:
        def __init__(self, level="L1", seed=4242, budget=3000, acquisitions=0):
            self.level, self.seed = level, seed
            self.budget, self.acquisitions = budget, acquisitions
            self.calls = 0

        def info(self):
            return {"level": self.level, "seed": self.seed, "budget": self.budget,
                    "acquisitions": self.acquisitions, "camera": "bm_ceta"}

        def reset(self):
            pass

        def set_lens(self, name, value):
            pass

        def set_deflector(self, name, x, y):
            pass

        def set_specimen(self, inserted):
            pass

        def set_ht_offset(self, volts):
            pass

        def acquire(self, exposure_s=0.01, binning=4):
            self.calls += 1
            self.acquisitions += 1
            return {"image": np.zeros((8, 8), dtype=np.uint32), "pixel_size_m": 14e-6,
                    "beam_current_A": 1e-9, "electrons": 1e7}

        def state(self):
            return {"acquisitions": self.acquisitions}

    plan = build_plan("L1")
    output = tmp_path / "run"
    manifest = acquire.run_plan(FakeServer(), plan, output, backend="server", quiet=True)
    assert manifest["seed"] == 4242
    assert manifest["server_info"]["level"] == "L1"
    assert manifest["server_info"]["budget"] == 3000

    with pytest.raises(RuntimeError, match="level"):
        acquire.run_plan(FakeServer(level="L2"), plan, tmp_path / "other",
                         backend="server", quiet=True)

    with pytest.raises(RuntimeError, match="budget"):
        acquire.run_plan(FakeServer(budget=10), plan, tmp_path / "third",
                         backend="server", quiet=True)
