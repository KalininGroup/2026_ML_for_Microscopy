# Before Valency (Claude only)

The alignment code exactly as it stood at git tag `pre-valency` (commit d5d84e3, Dec 14, 18:15 Pacific), before any Valency search. The method came from first-principles optics and the dry run: a two-image speckle fit at a known defocus offset (4 rounds), then a staged Powell polish on Ronchigram flatness. The same code is on branch `before-valency`. `align/` stays as it was at the tag; only this README and rerun outputs are added here.

| Test | Score |
|---|---|
| Twin, seeds 1-10, corrector | 81.8, 9 of 10 aligned (`align/results/eval01_corrector.txt`) |
| Random films, 10 draws, 141 images (exp08) | 40.1, 3 of 10 aligned |

After Valency, on the same tests: twin 90.9 (10 of 10), random films 80.6 (6 of 10). See `align/LOG.md` in the project root.

## Rerun

Twin score, from the project root (needs Node on the path and the pinned simulator in `vendor/`):

```
$env:PYTHONUTF8 = "1"; $env:Path = "C:\Program Files\nodejs;" + $env:Path
cd vendor/TEM-view-hackathon-2026/challenges/02-auto-alignment
uv run --project ../../../.. python evaluate.py ../../../../before_valency/align/submission.py --seeds 1-10 --task corrector-ronch
```

Random-film score, from this folder:

```
uv run --project .. python align/exp08_budget141.py
```
