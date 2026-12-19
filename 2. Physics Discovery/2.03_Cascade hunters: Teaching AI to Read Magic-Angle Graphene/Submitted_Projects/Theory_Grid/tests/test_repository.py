import ast
import re
import subprocess
import tokenize
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
ALLOWED_IMPORTS = {"data": set(), "models": set(), "solver": {"data"}}


def _published_files() -> dict[str, str]:
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    listing = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
    names = listing.stdout.splitlines()
    return {name: (ROOT / name).read_text(errors="ignore") for name in names}


def _is_docstring(node: ast.AST) -> bool:
    is_constant = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    return is_constant and isinstance(node.value.value, str)


def test_no_file_contains_an_absolute_path():
    machine_path = re.compile(r"(?<![\w.~])/(?:home\w*|mnt|tmp|Users|root|data|scratch)/")
    offenders = [name for name, text in _published_files().items() if machine_path.search(text)]
    assert offenders == []


def test_official_repositories_are_located_only_in_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    files = _published_files()
    for source in project["tool"]["uv"]["sources"].values():
        holders = {name for name, text in files.items() if source["git"] in text}
        assert holders == {"pyproject.toml", "uv.lock"}


def test_both_readmes_state_the_same_numbers():
    number = re.compile(r"\d+(?:[.,]\d+)*")
    english, japanese = (
        set(number.findall((ROOT / name).read_text())) for name in ("README.md", "README.ja.md")
    )
    assert english == japanese


def test_packages_import_only_what_they_may():
    for name, allowed in ALLOWED_IMPORTS.items():
        forbidden = ALLOWED_IMPORTS.keys() - {name} - allowed
        for file in (ROOT / "src" / "cascade_sol" / name).glob("*.py"):
            imported = {other for other in forbidden if f"cascade_sol.{other}" in file.read_text()}
            assert imported == set(), file.name


def test_code_has_no_comments_and_no_docstrings():
    for name, text in _published_files().items():
        if name.endswith(".py"):
            tokens = tokenize.generate_tokens(iter(text.splitlines(keepends=True)).__next__)
            assert not any(token.type == tokenize.COMMENT for token in tokens), name
            assert not any(_is_docstring(node) for node in ast.walk(ast.parse(text))), name
