"""CPU checks of the E17 evaluation guard on fabricated checkpoint dicts (no model, no image)."""

import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "data/processed/index.json").exists() or not (ROOT / "results/other_sem/manifest.csv").exists():
    pytest.skip("needs data/processed and the other-microscope manifest", allow_module_level=True)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e15_extra_images as ex  # noqa: E402
import e16_shells as sh  # noqa: E402
import e17_evaluate as e17  # noqa: E402
from ours.common import LeakageError, resolve_fold  # noqa: E402
from reliable_sem.core import Dataset  # noqa: E402

FOLD, SPECIMEN = "outer_AsCast", "AsCast"


@pytest.fixture(scope="module")
def ctx():
    ds = Dataset(ROOT / "data/processed")
    spec = resolve_fold(ds, FOLD)
    specimen_of = {r["roi"]: r["specimen"] for r in ds.regions}
    train = [r["roi"] for r in ds.regions if r["specimen"] != SPECIMEN]
    extra = [int(i) for i in ex.select_extra(FOLD).file_id]
    man = pd.read_csv(ex.MANIFEST)
    held_view = int(man[man.specimen == SPECIMEN].file_id.iloc[0])
    vega = int(man[(man["sem"] == "VEGA3 XMH") & (man.specimen != SPECIMEN)].file_id.iloc[0])
    e17_ck = {"fold": FOLD, "seed": 0, "config": {"training_rois": train},
              "settings": {"e15_extra_file_ids": extra, "e16_shells": copy.deepcopy(sh.SHELL), "e17_shells_on_extra": "BSE"}}
    starter_ck = {"fold": FOLD, "seed": 0, "config": {"training_rois": train}, "settings": {}}
    return {"spec": spec, "specimen_of": specimen_of, "e17": e17_ck, "starter": starter_ck, "held_view": held_view,
            "vega": vega, "held_roi": spec.predict_rois[0]}


def check(ctx, ck, e17_mode=True):
    e17.install_guard(e17_mode)
    e17.check_model_e17(ck, FOLD, 0, SPECIMEN, ctx["spec"], ctx["specimen_of"], e15=False)


def test_e17_checkpoint_passes_and_guard_is_installed(ctx):
    check(ctx, ctx["e17"])
    assert e17.ev.check_model is e17.check_model_e17


def test_refuses_missing_or_changed_shells(ctx):
    ck = copy.deepcopy(ctx["e17"])
    del ck["settings"]["e16_shells"]
    with pytest.raises(SystemExit):
        check(ctx, ck)
    ck = copy.deepcopy(ctx["e17"])
    ck["settings"]["e16_shells"]["p"] = 0.6
    with pytest.raises(SystemExit):
        check(ctx, ck)


def test_refuses_missing_extras_held_out_view_and_vega3(ctx):
    ck = copy.deepcopy(ctx["e17"])
    del ck["settings"]["e15_extra_file_ids"]
    with pytest.raises(LeakageError):
        check(ctx, ck)
    for bad in (ctx["held_view"], ctx["vega"]):
        ck = copy.deepcopy(ctx["e17"])
        ck["settings"]["e15_extra_file_ids"] = ck["settings"]["e15_extra_file_ids"] + [bad]
        with pytest.raises(LeakageError):
            check(ctx, ck)


def test_refuses_held_out_region_and_wrong_seed(ctx):
    ck = copy.deepcopy(ctx["e17"])
    ck["config"]["training_rois"] = ck["config"]["training_rois"] + [ctx["held_roi"]]
    with pytest.raises(SystemExit):
        check(ctx, ck)
    ck = copy.deepcopy(ctx["e17"])
    ck["seed"] = 1
    with pytest.raises(SystemExit):
        check(ctx, ck)


def test_starter_mode_refuses_e17_and_accepts_starter(ctx):
    check(ctx, ctx["starter"], e17_mode=False)
    with pytest.raises(SystemExit):
        check(ctx, ctx["e17"], e17_mode=False)
    with pytest.raises(LeakageError):
        check(ctx, ctx["starter"], e17_mode=True)


def test_main_refuses_other_output_and_runs_dirs():
    with pytest.raises(SystemExit):
        e17.main(["--out", str(ROOT / "results/e16_shells")])
    with pytest.raises(SystemExit):
        e17.main(["--runs", "runs_e16"])
