# Results files

Raw output of the kit's own scorer (`challenges/02-auto-alignment/evaluate.py`, unmodified) and the
measurements behind the focus calibration. Everything here was produced on Dec 17, 2026 in a cloud Linux
workspace (Python 3.13.18, numpy 2.5.5, scipy 1.18.1, Node 22.23.5), from a clone of branch `scaffold` with the
final `submissions/tem_align.py`, TEM-view at the kit's pinned commit `54f8bba`. Seeds 1-3 with the earlier file
reproduced the laptop's numbers exactly before anything was changed.

| Folder | What it holds |
| --- | --- |
| `final/` | The final submission: seeds 1-10 and 11-20 (both tasks), seeds 21-70 and 121-220 (focus task). `.txt` is the printed table, `.json` the per-episode metrics |
| `calibration/` | Training seeds only (1001-1020): what `fit_ctf` reads against the true defocus and astigmatism. Made by `scripts/focus_calibration.py` |
| `independent_check_dec17/` | The earlier independent re-run that found the two focus failures: first version, the fix without calibration, and the kit baseline on seeds 1-120 |

Seeds 121-220 were not used by anything before the final file was frozen.
