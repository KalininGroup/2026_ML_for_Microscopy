"""Small I/O helpers for the thermal-drift digital twin (stdlib only)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file and require a top-level object."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {p}")
    return data


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
        fh.write("\n")


def write_csv(
    path: str | Path,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, Any] | Sequence[Any]],
    header_comment: str | None = None,
) -> None:
    """Write a CSV with an optional leading ``#`` provenance comment line."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        if header_comment:
            fh.write(f"# {header_comment}\n")
        writer = csv.writer(fh)
        writer.writerow(list(columns))
        for row in rows:
            if isinstance(row, Mapping):
                writer.writerow([row.get(c, "") for c in columns])
            else:
                writer.writerow(list(row))


def write_dict_rows(path: str | Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None,
                    header_comment: str | None = None) -> None:
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    write_csv(path, columns, rows, header_comment=header_comment)


def fmt_float(value: float, digits: int = 8) -> str:
    """Compact but sufficient precision for CSV output."""
    return f"{float(value):.{digits}g}"
