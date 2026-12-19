"""Which (challenge, seed, source) combinations to run. Holdout seeds are skipped by default."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from microscopy import challenges, config
from microscopy.instrument.fixtures import fixture_dirs


@dataclass(frozen=True)
class Case:
    challenge_id: str
    specimen: str
    seed: int
    source: str  # fake | fixtures | live
    fixture: Path | None = None

    @property
    def name(self) -> str:
        return f"{self.challenge_id}-s{self.seed}-{self.source}"


def is_holdout(seed: int) -> bool:
    return seed % config.HOLDOUT_MODULUS == 0


def build_cases(source: str, specimens=None, seeds=None, challenge_ids=None, include_holdout: bool = False,
                fixtures_root: Path | None = None) -> tuple[list[Case], list[int]]:
    """Returns (cases, skipped_holdout_seeds)."""
    specimens = specimens or list(challenges.CHALLENGE_SPECIMENS)
    cids = [c for c in challenges.challenge_ids() if challenges.spec(c).specimen in specimens]
    if challenge_ids:
        cids = [c for c in cids if c in challenge_ids]
    skipped: set[int] = set()
    cases: list[Case] = []
    if source == "fixtures":
        for d in fixture_dirs(fixtures_root or config.FIXTURES_DIR, specimens, seeds):
            seed = int(d.name)
            if is_holdout(seed) and not include_holdout:
                skipped.add(seed)
                continue
            cases += [Case(c, d.parent.name, seed, source, d) for c in cids if challenges.spec(c).specimen == d.parent.name]
        return cases, sorted(skipped)
    for seed in seeds or config.DEFAULT_DEV_SEEDS:
        if is_holdout(seed) and not include_holdout:
            skipped.add(seed)
            continue
        cases += [Case(c, challenges.spec(c).specimen, seed, source) for c in cids]
    return cases, sorted(skipped)
