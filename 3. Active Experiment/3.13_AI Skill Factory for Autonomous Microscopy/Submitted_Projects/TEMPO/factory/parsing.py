"""Robust, side-effect-free parsing of model replies, plus source hashing for de-duplication."""
from __future__ import annotations

import ast
import hashlib
import json
import re


class ParseError(ValueError):
    pass


_FENCE = re.compile(r"```(?:python|py|json)?\s*\n(.*?)```", re.S | re.I)


def extract_code(text: str) -> str:
    """Return Python source from a reply: the first fenced block if present, else the whole stripped text."""
    if not text or not text.strip():
        raise ParseError("empty reply")
    m = _FENCE.search(text)
    code = (m.group(1) if m else text).strip()
    if not code:
        raise ParseError("empty code block")
    return code


def extract_json(text: str):
    """Return the first JSON value (array/object) found in a reply."""
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    dec = json.JSONDecoder()
    for i, ch in enumerate(body):
        if ch in "[{":
            try:
                val, _ = dec.raw_decode(body[i:])
                return val
            except json.JSONDecodeError:
                continue
    raise ParseError("no JSON value found")


def source_hash(src: str) -> str:
    return hashlib.sha256(src.replace("\r\n", "\n").strip().encode()).hexdigest()


class _Canon(ast.NodeTransformer):
    """Alpha-rename local names in order of first appearance (parameters keep position)."""

    def __init__(self):
        self.map = {}

    def _n(self, name):
        if name in ("abs", "len", "range", "int", "float", "round", "sum", "min", "max", "sorted", "sqrt"):
            return name
        return self.map.setdefault(name, f"v{len(self.map)}")

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = "choose"
        return node


def canonical_hash(src: str) -> str:
    """Hash invariant to comments, whitespace, formatting and consistent variable renaming.

    Falls back to the raw-source hash if the code does not parse (syntax errors are never "equivalent").
    """
    try:
        tree = _Canon().visit(ast.parse(src))
        return hashlib.sha256(ast.dump(tree, annotate_fields=False, include_attributes=False).encode()).hexdigest()
    except SyntaxError:
        return source_hash(src)
