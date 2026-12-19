"""Safe evaluation of pre-registered prediction expressions (whitelisted AST; no attribute access, no imports)."""

from __future__ import annotations

import ast
import math
import operator as op
from typing import Any

import numpy as np

from mic3 import physics

_BINOPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow,
           ast.Mod: op.mod, ast.FloorDiv: op.floordiv}
_UNOPS = {ast.UAdd: op.pos, ast.USub: op.neg}

FUNCTIONS: dict[str, Any] = {
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "atan": math.atan, "abs": abs, "min": min, "max": max, "pi": math.pi, "e": math.e,
    "factorial": math.factorial, "hypot": math.hypot,
}
for _name in ("wavelength_A", "relativistic_chromatic_factor", "interaction_parameter", "ctf_zero_k",
              "scherzer_defocus_A", "focal_spread_A", "information_limit_A", "airy_fwhm_A",
              "ronchigram_flat_radius_mrad", "debye_waller_B", "debye_waller_ratio", "fcc_g",
              "poisson_plural_ratio", "eds_fwhm_eV", "shot_noise_snr", "electrons_per_pixel"):
    FUNCTIONS[_name] = getattr(physics, _name)
FUNCTIONS["ronch_radial_ring_mrad"] = lambda Cs_A, df_A: physics.ronchigram_infinite_mag_mrad(Cs_A, df_A)["radial"]
FUNCTIONS["ronch_azimuthal_ring_mrad"] = lambda Cs_A, df_A: physics.ronchigram_infinite_mag_mrad(Cs_A, df_A)["azimuthal"]


class ExpressionError(ValueError):
    pass


def variable_name(config_key: str) -> str:
    """'profile.Cc' -> 'profile_Cc'; 'ab.A1' -> 'ab_A1'; plain settings unchanged."""
    return config_key.replace(".", "_")


def names_in(expr: str) -> set[str]:
    return {n.id for n in ast.walk(ast.parse(expr, mode="eval")) if isinstance(n, ast.Name)}


def safe_eval(expr: str, variables: dict[str, Any]) -> Any:
    tree = ast.parse(expr, mode="eval")
    env = {**FUNCTIONS, **variables}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ExpressionError(f"unknown name '{node.id}' in prediction expression")
            return env[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if isinstance(node, (ast.Tuple, ast.List)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS:
            fn = FUNCTIONS[node.func.id]
            return fn(*[ev(a) for a in node.args], **{k.arg: ev(k.value) for k in node.keywords})
        raise ExpressionError(f"disallowed syntax in expression: {ast.dump(node)[:80]}")

    val = ev(tree)
    if isinstance(val, (np.floating, np.integer)):
        val = val.item()
    return val
