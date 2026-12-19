"""Log file of a scan: writer, reader and follower for the format in `copilot.contracts`.

One file per scan, JSON Lines. The writer appends one whole record per line and flushes, so another process
(viewer, MCP server) can follow the file while the scan runs.

    with LogWriter(path, world.header) as log:
        log.write(action); log.write(rec); log.write(tracker_rec)
        log.end(ScanEnd(lines_done))
    records = read_log(path)                     # typed records, header first
    follower = LogFollower(path); new = follower.poll()
"""
from __future__ import annotations

import os

from copilot.contracts import ScanEnd, ScanHeader, dumps, loads

__all__ = ["LogWriter", "LogFollower", "read_log"]


class LogWriter:
    """Writes the header at once, then one record per `write`. `array_dtype`: "<f4" (default) or "<f8"."""

    def __init__(self, path, header: ScanHeader, *, array_dtype: str = "<f4"):
        if not isinstance(header, ScanHeader):
            raise TypeError("the first record of a log is a ScanHeader")
        self.path = os.fspath(path)
        self._dtype = array_dtype
        self._f = open(self.path, "w", encoding="utf-8", newline="\n")
        self._ended = False
        self.write(header)

    def write(self, record) -> None:
        if self._ended:
            raise ValueError("the log already has its end record")
        self._f.write(dumps(record, array_dtype=self._dtype) + "\n")
        self._f.flush()
        self._ended = isinstance(record, ScanEnd)

    def end(self, record: ScanEnd) -> None:
        self.write(record)

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "LogWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class LogFollower:
    """Reads a log that may still be growing. `poll()` returns the records completed since the last call;
    a last line without its newline is kept for the next call. A missing file counts as empty. A complete
    line that cannot be read is skipped and kept in `bad_lines`, so one broken record never costs the others."""

    def __init__(self, path):
        self.path = os.fspath(path)
        self._pos = 0
        self._tail = b""
        self.bad_lines: list[bytes] = []

    def poll(self) -> list:
        try:
            with open(self.path, "rb") as f:
                f.seek(self._pos)
                data = f.read()
        except FileNotFoundError:
            return []
        self._pos += len(data)
        lines = (self._tail + data).split(b"\n")
        self._tail = lines.pop()
        records = []
        for line in lines:
            if line.strip():
                try:
                    records.append(loads(line.decode("utf-8")))
                except (ValueError, TypeError, KeyError):     # includes JSON and UTF-8 errors
                    self.bad_lines.append(line)
        return records


def read_log(path) -> list:
    """All complete records of a log file, in order."""
    return LogFollower(path).poll()
