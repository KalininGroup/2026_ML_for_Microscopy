"""One place that picks the real T1/T2/T5 modules, or the stubs until they merge."""

try:
    from mh3.labels import FERRITE, IGNORE, MARTENSITE  # noqa: F401
except ImportError:
    from mh3._stubs import FERRITE, IGNORE, MARTENSITE  # noqa: F401

try:
    from mh3.data import load_pair, load_split  # noqa: F401
except ImportError:
    from mh3._stubs import load_pair, load_split  # noqa: F401

try:
    from mh3.metrics import error_map, score_set  # noqa: F401
except ImportError:
    from mh3._stubs import error_map, score_set  # noqa: F401

try:
    from mh3.logbook import append_row, read_rows  # noqa: F401
except ImportError:
    from mh3._stubs import append_row, read_rows  # noqa: F401
