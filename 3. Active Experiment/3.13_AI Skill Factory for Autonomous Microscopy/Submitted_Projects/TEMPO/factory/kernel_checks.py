"""Static validation (AST allow-list) and numerical oracle checks for model-written kernels.

Ported from the working Refined-era checkers (``planner_check.py`` / ``check_kernel.py``) with structured
error codes so that failures can be diagnosed automatically.

IMPORTANT: this module *executes* validated kernels. It must only be called inside the sandbox worker
(``sandbox.py``) or from tests that use trusted source. The AST allow-list is the first line of defence,
not a security boundary on its own.
"""
from __future__ import annotations

import ast
import hashlib
import math

ALLOWED = (ast.arguments, ast.arg, ast.If, ast.For, ast.Assign, ast.AugAssign, ast.Return, ast.Name, ast.Load,
           ast.Store, ast.Constant, ast.Tuple, ast.List, ast.Subscript, ast.Slice, ast.Call, ast.BinOp, ast.UnaryOp,
           ast.Compare, ast.BoolOp, ast.IfExp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub,
           ast.UAdd, ast.Not, ast.And, ast.Or, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
           ast.Break, ast.Continue)
FUNCS = {f.__name__: f for f in (abs, len, range, int, float, round, sum, min, max, sorted, math.sqrt)}
MAX_NODES = 1300


class KernelRejected(ValueError):
    """Static rejection with a machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def validate_kernel(src: str) -> str:
    """Return normalized source (``ast.unparse``) or raise KernelRejected."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        raise KernelRejected("SYNTAX", f"{e.msg} (line {e.lineno})")
    if any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(tree)):
        raise KernelRejected("UNSUPPORTED_DEPENDENCY", "imports are not allowed in generated kernels")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise KernelRejected("BAD_INTERFACE", "expected exactly one function definition")
    f = tree.body[0]
    if f.name != "choose" or ast.unparse(f.args) != "xs, ys" or f.decorator_list or f.returns:
        raise KernelRejected("BAD_INTERFACE", "signature must be exactly: def choose(xs, ys)")
    if len(list(ast.walk(f))) > MAX_NODES:
        raise KernelRejected("TOO_LONG", f"more than {MAX_NODES} AST nodes")
    for n in ast.walk(f):
        if n is f:
            continue
        if not isinstance(n, ALLOWED):
            raise KernelRejected("FORBIDDEN_SYNTAX", f"{type(n).__name__} is not allowed")
        if isinstance(n, ast.Name) and (n.id.startswith("_") or n.id == "choose"):
            raise KernelRejected("FORBIDDEN_NAME", n.id)
        if isinstance(n, ast.Constant) and (type(n.value) not in (int, float, bool) or not abs(n.value) <= 1e9):
            raise KernelRejected("BAD_CONSTANT", "numeric literals only, |value| <= 1e9")
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in FUNCS or n.keywords):
            raise KernelRejected("FORBIDDEN_CALL", "only plain calls to " + ",".join(FUNCS))
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
            raise KernelRejected("FORBIDDEN_SYNTAX", "item assignment is not allowed")
        if isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and getattr(n.iter.func, "id", "") == "range":
            if not all(isinstance(k, ast.Constant) and abs(k.value) <= 64 or isinstance(k, ast.Name)
                       or isinstance(k, ast.Call) and getattr(k.func, "id", "") == "len" for k in n.iter.args):
                raise KernelRejected("BAD_LOOP", "range() bounds must be small constants, names or len()")
    return ast.unparse(tree)


def compile_kernel(clean: str):
    ns = {"__builtins__": FUNCS}
    exec(compile(clean, "<generated kernel>", "exec"), ns)
    return ns["choose"]


# ---------------------------------------------------------------------------
# Numerical oracles (hand-written known-answer tests; never see simulator data)
# ---------------------------------------------------------------------------
class OracleFailure(ValueError):
    def __init__(self, message: str, code: str = "ORACLE_MISMATCH"):
        super().__init__(message)
        self.code = code


def _planner_oracle(fn) -> dict:
    errors, frames = [], []
    for true in range(-3000, 3001, 25):
        xs, ys = [], []
        x = None
        for _ in range(18):
            x, done = fn(xs[:], ys[:])
            if type(done) is not bool or type(x) not in (float, int) or not -3800 <= x <= 3800:
                raise OracleFailure("Invalid offset or done flag", "ORACLE_INVALID_OUTPUT")
            if done and len(xs) >= 3:
                break
            if done or len(xs) >= 17 or any(abs(x - v) < .01 for v in xs):
                raise OracleFailure(f"Duplicate or frame-budget error at target {true}, history {xs}", "ORACLE_DUPLICATE_OR_BUDGET")
            xs.append(float(x))
            ys.append(.01 + ((x - true) / 3000) ** 2)
        errors.append(abs(x - true))
        frames.append(len(xs))
    stats = dict(cases=len(errors), worst_nm=max(errors), frames=max(frames), failed=sum(e >= 50 for e in errors))
    if stats["failed"]:
        raise OracleFailure(f"Quadratic sweep failures {stats}", "ORACLE_MISMATCH")
    return stats


def run_oracle(task: str, clean: str, params: dict | None = None) -> dict:
    """Execute the kernel against known-answer cases. Returns ``{'cases': n, ...}`` or raises OracleFailure.

    ``params['c2_walk_target_nm']``: walk of a centred C2 aperture on the profiled twin (default: the historical
    pinned value 1600, -1200, which the recorded Refined-era replies were validated against)."""
    params = params or {}
    tx, ty = (params.get("c2_walk_target_nm") or (1600.0, -1200.0))
    fn = compile_kernel(clean)
    if task == "tem_autofocus":
        if "sqrt" in clean:
            raise OracleFailure("autofocus adapter does not provide sqrt", "ORACLE_INVALID_OUTPUT")
        return _planner_oracle(fn)
    cases = 0
    outputs = []

    def test(x, y, want):
        nonlocal cases
        got = fn(x, y)
        outputs.append(repr(got))
        if isinstance(want, bool):
            ok = got is want
        elif isinstance(want, tuple):
            ok = type(got) is tuple and len(got) == 2 and all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(got, want))
        else:
            ok = isinstance(got, (int, float)) and not isinstance(got, bool) and math.isclose(got, want, abs_tol=1e-6)
        if not ok:
            raise OracleFailure(f"xs={x} ys={y} wanted {want} got {got}")
        cases += 1

    if task == "center_c2_aperture":
        for a in range(-12, 13):
            for n in (1, 2, 3, 10, 11):
                k = max(-9, min(9, a))
                test([tx - a * 348] * n, [ty - a * 348] * n, (k, -k))
        test([tx] * 8 + [100000], [ty] * 8 + [-80000], (0, 0))
    elif task == "eucentric_height":
        for col in range(-120, 121):
            val = col * 1000
            test([0, col, 12], [.01, 10], val if abs(val) <= 115000 else 200000)
        for x, y, w in [([3, -4, 20], [.01, 2], -1000), ([1, 2, 10], [.01, 2], 200000), ([0, 1, 20], [.01, 2], 0), ([1, 0, 15], [0, 2], 200000)]:
            test(x, y, w)
    elif task == "find_particles":
        for ar in (1, 1.5, 2.3, 2.4, 4, 12):
            for d in range(1, 155):
                for lo, hi in [(1, 1.6), (3, 50)]:
                    test([d, ar], [20, 60, lo, hi], (lo == 3) == (ar > 2.3) and 20 <= d * (.80 if ar > 2.3 else .86) <= 60)
    elif task == "raster_count":
        for r in range(0, 81, 5):
            for c in range(0, 81, 5):
                for dr, dc in [(4, 5), (3, 6), (6, 15), (10, 10), (20, 20)]:
                    for cos, sin in [(1, 0), (0, 1), (.6, .8)]:
                        x, y = c + dc / 2 - 50, r + dr / 2 - 50
                        test([r, r + dr, c, c + dc], [100, 1, 40, 60, cos, sin],
                             min(r, c) > 0 and max(r + dr, c + dc) < 100 and dr >= 4 and dc < 2.4 * dr
                             and abs(cos * x + sin * y) < 20 and abs(sin * x - cos * y) < 30)
    else:
        raise OracleFailure(f"no oracle for task {task}", "NO_ORACLE")
    # behaviour fingerprint: identical outputs on every probe => behaviourally equivalent kernel (stronger dedupe than text)
    return dict(cases=cases, behaviour_hash=hashlib.sha256("\n".join(outputs).encode()).hexdigest())
