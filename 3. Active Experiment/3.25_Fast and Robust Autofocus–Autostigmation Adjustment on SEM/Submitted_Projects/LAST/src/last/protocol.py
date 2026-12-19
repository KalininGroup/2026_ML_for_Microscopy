"""Immutable evaluation inputs and explicit asset checks."""

import hashlib
import json
from pathlib import Path
from typing import Any

ASSETS = Path(__file__).resolve().parent / "assets"
ZERO = (0, 0, 0)
Position = tuple[int, int, int]

SOURCE_SHA256 = "472b4baf50719e1aa5a462c5175bde7c57c62be33f3d6a8270a495b6f4ed778c"
DATA_SHA256 = "2d639973944f99e5e3b1583fceb8c7b4bda495ad13b53484b8b1b4d4bcc23886"
MODEL_SHA256 = "28cf2afde8df51746a1cd12d72c753e9840788c0bbfcf6eb97bd2850c253d54f"
PROTOCOL_SHA256 = "8bf9563a316ccbc6be38334b459b2cda36a789a9c8034ae3cc05b846f2f3dc4b"
EPISODES_SHA256 = "c781c888814f17ab8b7f6abeb2573439137d6bc0da3b965980a41dddbd01521e"
TRACES_SHA256 = "1529dcbffe99cd9955dd9a35bd4956c27297e9701ec2dc3729f6c097b49b98b7"
LEARNED_ARMS = ("L", "L+E", "L+E+F")
CLASSICAL_ARMS = ("fresh", "center", "history", "hill", "hill_history", "verified")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )


def load_protocol() -> dict[str, Any]:
    path = ASSETS / "protocol.json"
    verify_file(path, PROTOCOL_SHA256)
    return json.loads(path.read_bytes())


def add(first: Position, second: Position) -> Position:
    return tuple(a + b for a, b in zip(first, second, strict=True))
