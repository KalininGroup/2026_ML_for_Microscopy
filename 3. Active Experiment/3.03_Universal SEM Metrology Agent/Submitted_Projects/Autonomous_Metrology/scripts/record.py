"""Record sandbox sessions into fixtures/<specimen>/<seed>/ for offline work.

Uses YOUR sandbox, one session at a time (connect() closes your previous sandbox).
About 46 frames and ~150 requests per seed (~1-3 min). Nothing is submitted.

    uv run python scripts/record.py                                  # 4 challenge specimens x dev seeds 1,2,3
    uv run python scripts/record.py --specimens soimems --seeds 7 8
    uv run python scripts/record.py --specimens mems cpu --seeds 1   # non-challenge specimens work too
    uv run python scripts/record.py --fake                           # dry run against FakeInstrument (no key)

Then share them: uv run python scripts/pack_fixtures.py (see README "Fixtures").
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from microscopy import challenges, config
from microscopy.instrument.fixtures import record_fixture


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--specimens", nargs="+", default=list(challenges.CHALLENGE_SPECIMENS))
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--out", default=str(config.FIXTURES_DIR))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--fake", action="store_true", help="record from FakeInstrument instead of the sandbox")
    a = p.parse_args(argv)

    for specimen in a.specimens:
        cids = challenges.challenges_for(specimen)
        for seed in a.seeds:
            if seed % config.HOLDOUT_MODULUS == 0:
                print(f"note: seed {seed} is a HOLDOUT seed (harness skips it unless --include-holdout)")
            out = Path(a.out) / specimen / str(seed)
            if (out / "meta.json").exists() and not a.overwrite:
                print(f"skip {out} (exists; --overwrite to redo)")
                continue
            if out.exists():
                shutil.rmtree(out)
            print(f"recording {specimen} seed {seed} -> {out}")
            if a.fake:
                from microscopy.instrument.fake import FakeInstrument

                inst = FakeInstrument.for_challenge(cids[0], seed=seed, scored=False) if cids else None
                if inst is None:
                    print("  --fake needs a challenge specimen")
                    continue
            else:
                from microscopy.instrument import connect

                inst = connect(specimen=specimen, seed=seed)
            try:
                record_fixture(inst, specimen, seed, out, challenge_id=cids[0] if cids else None)
            finally:
                inst.s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
