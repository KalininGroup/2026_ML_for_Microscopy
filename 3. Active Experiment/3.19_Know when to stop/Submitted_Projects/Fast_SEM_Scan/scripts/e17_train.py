"""E17 (post hoc): train one outer U-Net with E15's extra images and E16's painted shells together.

    .venv/Scripts/python.exe -I -u scripts/e17_train.py --fold outer_Q980_9h_AC --seed 0

Choices fixed before the run: logs/e17_choices_before_run.md. Runs scripts/e15_train_extra.py (guards, extra
images, half-starter half-extra sampling) with its two patch sources replaced, in this process only, by the
shell-painting source of scripts/e16_shells.py. No file of src/ours, E15 or E16 is edited.
Output: runs_e17/<fold>/seed<k>/ (plus e17.json); log rows in logs/e17_training_log.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
import e15_train_extra as t15  # noqa: E402
import e16_shells as sh  # noqa: E402
from ours import train as ours_train  # noqa: E402
from ours.augment import PatchSource  # noqa: E402
from ours.common import VIEWS, LeakageError, run_dir, sha256_file  # noqa: E402

CHOICES = ROOT / "logs" / "e17_choices_before_run.md"
LOG_CSV = ROOT / "logs" / "e17_training_log.csv"


class ExtraShellSource(sh.ShellPatchSource):
    """E15's extra-image source (each image is one pseudo-region whose four views are the same array) with
    E16's painting on BSE images only. The maps of a region are shared with the starter source."""

    def __init__(self, images, targets, keys, settings, seed, *, maps, bse_keys, shell):
        PatchSource.__init__(self, images, targets, keys, settings, seed)
        self.shell, self.maps, self.bse_keys = dict(shell), maps, frozenset(bse_keys)

    def decide(self, idx, p=None):
        p = self.params(idx) if p is None else p
        return super().decide(idx, {**p, "view": "bse_low" if p["roi"] in self.bse_keys else "se_low"})


def extra_shell_source(starter, extra_images, extra_roi, bse_ids, targets, settings, seed, shell=sh.SHELL):
    keys = [ex.extra_key(f) for f in sorted(extra_images)]
    images = {(ex.extra_key(f), v): a for f, a in extra_images.items() for v in VIEWS}
    return ExtraShellSource(images, {ex.extra_key(f): targets[extra_roi[f]] for f in extra_images}, keys, settings,
                            seed, maps={ex.extra_key(f): starter.maps[extra_roi[f]] for f in extra_images},
                            bse_keys=[ex.extra_key(f) for f in bse_ids], shell=shell)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--out-root" not in argv:
        argv += ["--out-root", "runs_e17"]
    if "--log-csv" not in argv:
        argv += ["--log-csv", str(LOG_CSV)]
    a = t15.parse_args(argv)
    rows = ex.select_extra(a.fold)  # guarded list; raises LeakageError on any view of the held-out specimen
    bse_ids = [int(r.file_id) for r in rows.itertuples(index=False) if r.detector == "BSE"]
    held: dict = {}
    orig_load, orig_settings = ours_train.load_training_arrays, ours_train.fold_settings

    def load_training_arrays(access, settings):
        images, targets = orig_load(access, settings)
        if ex.held_out_of(a.fold) in access.spec.train_specimens:
            raise LeakageError("held-out specimen among the training specimens")
        held["labels"] = sh.load_shell_labels(access, access.spec.train_rois)
        return images, targets

    def starter_source(images, targets, rois, settings, seed):
        held["starter"] = sh.ShellPatchSource(images, targets, rois, settings, seed, labels=held.pop("labels"),
                                              shell=sh.SHELL)
        return held["starter"]

    ours_train.load_training_arrays = load_training_arrays
    ours_train.fold_settings = lambda args: {**orig_settings(args), "e16_shells": sh.SHELL, "e17_shells_on_extra": "BSE"}
    ex.PatchSource = starter_source
    ex.extra_source = lambda imgs, roi_of, targets, settings, seed: extra_shell_source(
        held["starter"], imgs, roi_of, bse_ids, targets, settings, seed)
    out = run_dir(a.out_root, a.fold, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "e17.json").write_text(json.dumps({
        "fold": a.fold, "seed": a.seed, "e16_shells": sh.SHELL, "painted_extra_ids": bse_ids,
        "choices_sha256": sha256_file(CHOICES),
        "script_sha256": {p: sha256_file(ROOT / "scripts" / p) for p in
                          ("e15_extra_images.py", "e15_train_extra.py", "e16_shells.py", "e17_train.py")},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"E17: shells on starter BSE views and {len(bse_ids)} of {len(rows)} extra images (BSE)", flush=True)
    return t15.main(argv)


if __name__ == "__main__":
    sys.exit(main())
