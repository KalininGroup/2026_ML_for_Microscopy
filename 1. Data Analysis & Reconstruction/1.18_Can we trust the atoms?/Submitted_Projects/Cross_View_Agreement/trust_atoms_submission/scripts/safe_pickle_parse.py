"""Data-only pickle parser: interprets the opcode stream symbolically, never calls any
pickled callable (no find_class, no REDUCE/NEWOBJ/BUILD execution). Numeric arrays are
rebuilt from raw bytes with np.frombuffer under an allowlist of plain numeric dtypes.

Only the opcodes needed by this dataset are supported; anything else raises.
"""
import pickletools

import numpy as np


class G:  # a global reference, kept as a name only
    __slots__ = ("mod", "name")

    def __init__(self, mod, name):
        self.mod, self.name = mod, name

    def __repr__(self):
        return f"G({self.mod}.{self.name})"


class Obj:  # result of REDUCE / NEWOBJ, with optional BUILD state; never executed
    __slots__ = ("kind", "func", "args", "state")

    def __init__(self, kind, func, args):
        self.kind, self.func, self.args, self.state = kind, func, args, None

    def __repr__(self):
        return f"Obj({self.kind},{self.func})"


ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "slice"),
    ("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"), ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.range", "RangeIndex"),
}
MARK = object()
NUMERIC = {"f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1"}


def parse(path):
    stack, memo = [], {}
    pop_mark = lambda: _pop_mark(stack)
    with open(path, "rb") as fh:
        for op, arg, _ in pickletools.genops(fh):
            n = op.name
            if n in ("PROTO", "FRAME"):
                continue
            if n == "STOP":
                break
            if n == "MARK":
                stack.append(MARK)
            elif n in ("EMPTY_DICT",):
                stack.append({})
            elif n == "EMPTY_LIST":
                stack.append([])
            elif n == "EMPTY_TUPLE":
                stack.append(())
            elif n in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
                       "SHORT_BINBYTES", "BINBYTES", "BINBYTES8", "BININT", "BININT1",
                       "BININT2", "LONG1", "LONG4", "BINFLOAT"):
                stack.append(arg)
            elif n == "BYTEARRAY8":
                stack.append(bytes(arg))
            elif n == "NONE":
                stack.append(None)
            elif n == "NEWTRUE":
                stack.append(True)
            elif n == "NEWFALSE":
                stack.append(False)
            elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
                k = int(n[-1])
                t = tuple(stack[-k:]); del stack[-k:]; stack.append(t)
            elif n == "TUPLE":
                stack.append(tuple(pop_mark()))
            elif n == "LIST":
                stack.append(list(pop_mark()))
            elif n == "APPEND":
                v = stack.pop(); stack[-1].append(v)
            elif n == "APPENDS":
                items = pop_mark(); stack[-1].extend(items)
            elif n == "SETITEM":
                v = stack.pop(); k = stack.pop(); stack[-1][_key(k)] = v
            elif n == "SETITEMS":
                items = pop_mark(); d = stack[-1]
                for i in range(0, len(items), 2):
                    d[_key(items[i])] = items[i + 1]
            elif n == "DICT":
                items = pop_mark(); stack.append({_key(items[i]): items[i + 1] for i in range(0, len(items), 2)})
            elif n == "MEMOIZE":
                memo[len(memo)] = stack[-1]
            elif n in ("BINPUT", "LONG_BINPUT", "PUT"):
                memo[arg] = stack[-1]
            elif n in ("BINGET", "LONG_BINGET", "GET"):
                stack.append(memo[arg])
            elif n == "STACK_GLOBAL":
                name = stack.pop(); mod = stack.pop()
                if (mod, name) not in ALLOWED_GLOBALS:
                    raise ValueError(f"disallowed global {mod}.{name}")
                stack.append(G(mod, name))
            elif n == "REDUCE":
                args = stack.pop(); f = stack.pop(); stack.append(Obj("reduce", f, args))
            elif n == "NEWOBJ":
                args = stack.pop(); cls = stack.pop(); stack.append(Obj("newobj", cls, args))
            elif n == "BUILD":
                st = stack.pop(); stack[-1].state = st
            elif n == "POP":
                stack.pop()
            else:
                raise ValueError(f"unsupported opcode {n}")
    if len(stack) != 1:
        raise ValueError("malformed pickle stack")
    return stack[0]


def _pop_mark(stack):
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is MARK:
            items = stack[i + 1:]; del stack[i:]
            return items
    raise ValueError("MARK not found")


def _key(k):
    return k if isinstance(k, (str, int, float, bytes, tuple, type(None))) else id(k)


def is_g(x, mod, name):
    return isinstance(x, G) and x.mod == mod and x.name == name


def dtype_of(d):
    if not (isinstance(d, Obj) and is_g(d.func, "numpy", "dtype")):
        raise ValueError(f"not a dtype: {d!r}")
    code = d.args[0]
    order = d.state[1] if d.state else "|"
    if code == "O8":
        return "object"
    if code not in NUMERIC:
        raise ValueError(f"dtype {code} not allowed")
    return np.dtype((order if order in "<>|=" else "|") + code)


def to_value(x):
    """Materialize data-only values: ndarrays, numpy scalars, slices, Index data."""
    if isinstance(x, Obj):
        if is_g(x.func, "numpy.core.multiarray", "_reconstruct"):
            _, shape, dt, fortran, raw = x.state
            dt = dtype_of(dt)
            if dt == "object":
                out = np.empty(len(raw), dtype=object)
                for k, v in enumerate(raw):  # element-wise: nested lists must not broadcast
                    out[k] = to_value(v)
                return out.reshape(shape, order="F" if fortran else "C")
            a = np.frombuffer(raw, dtype=dt)
            return a.reshape(shape, order="F" if fortran else "C").copy()
        if is_g(x.func, "numpy.core.multiarray", "scalar"):
            dt, raw = x.args
            return np.frombuffer(raw, dtype=dtype_of(dt))[0]
        if is_g(x.func, "builtins", "slice"):
            return slice(*x.args)
        if is_g(x.func, "pandas.core.indexes.base", "_new_Index"):
            cls, d = x.args
            if is_g(cls, "pandas.core.indexes.range", "RangeIndex"):
                return range(d["start"], d["stop"], d["step"])
            return to_value(d["data"])
        return x
    if isinstance(x, list):
        return [to_value(v) for v in x]
    if isinstance(x, tuple):
        return tuple(to_value(v) for v in x)
    return x
