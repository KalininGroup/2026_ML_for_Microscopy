"""E19 prediction guard and scorer on fabricated images, labels and counts. Never touches data/e19 of the repo."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e19_labels as L  # noqa: E402
import e19_predict as P  # noqa: E402
import e19_score as S  # noqa: E402

SIDE, CROP = 64, 32
PAGES = ("img1", "img2", "img3")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fake_image(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Bright matrix with dark blocks; the label (1 carbide, 2 shell on the blocks' rim, 3 unsure in one corner)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((SIDE, SIDE), np.uint8)
    for _ in range(5):
        y, x = rng.integers(0, SIDE - 12, 2)
        lab[y:y + 10, x:x + 12] = 1
        lab[y, x:x + 12] = 2
    lab[:3, :3] = 3
    img = np.where(lab == 0, 200, 60).astype(np.int16) + rng.integers(-5, 6, lab.shape)
    return np.clip(img, 0, 255).astype(np.uint8), lab


@pytest.fixture
def root(tmp_path):
    """A fabricated repository root: three prepared images and their prepared.csv, no labels yet."""
    (tmp_path / P.IMAGES_REL).mkdir(parents=True)
    (tmp_path / P.OUT_REL).mkdir(parents=True)
    rows, labels = [], {}
    for k, page in enumerate(PAGES, 1):
        img, lab = fake_image(k)
        rel = f"{P.IMAGES_REL}/e19_r{k}_fake.png"
        Image.fromarray(img, mode="L").save(tmp_path / rel)
        rows.append({"row": k, "page_id": page, "page_name": f"Image {page[-1]}", "prepared_file": rel,
                     "prepared_sha256": sha((tmp_path / rel).read_bytes())})
        labels[page] = lab
    with open(tmp_path / P.PREPARED_REL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"path": tmp_path, "rows": {r["page_id"]: r for r in rows}, "labels": labels}


def save_labels(root, who="Ann Example", pages=PAGES, done=None, sha_override=None, masks=None):
    expected = {p: {"name": root["rows"][p]["page_name"], "sha256": (sha_override or {}).get(p, root["rows"][p]["prepared_sha256"]),
                    "row": root["rows"][p]["row"], "prepared_file": root["rows"][p]["prepared_file"]} for p in pages}
    masks = masks or {p: root["labels"][p] for p in pages}
    obj = L.build_export_obj(who, masks, expected, done=done)
    ex = L.read_export(json.dumps(obj).encode(), expected=expected, check_files=False, size=(SIDE, SIDE), include_undone=True)
    r = root["path"]
    return L.write_labels(ex, labels_dir=r / P.LABELS_REL, sha_log=r / P.SHA_LOG_REL, root=r)


@pytest.fixture
def reads(monkeypatch):
    """Records every image the predictor decodes."""
    seen = []
    orig = P._read_image

    def spy(path):
        seen.append(Path(path).name)
        return orig(path)
    monkeypatch.setattr(P, "_read_image", spy)
    return seen


# ---------------------------------------------------------------- the refusal


def test_refuses_without_label_log(root, reads):
    with pytest.raises(P.LabelGuardError, match="does not exist"):
        P.guarded_inputs(root["path"], side=SIDE)
    assert reads == []


def test_refuses_when_a_listed_label_file_changed_or_is_missing(root, reads):
    d, written = save_labels(root)
    png = next(p for p in written if p.suffix == ".png")
    a = np.asarray(Image.open(png)).copy()
    a[10, 10] = 1 if a[10, 10] != 1 else 0
    Image.fromarray(a, mode="L").save(png)
    with pytest.raises(P.LabelGuardError, match="does not match"):
        P.guarded_inputs(root["path"], side=SIDE)
    png.unlink()
    with pytest.raises(P.LabelGuardError, match="does not exist"):
        P.guarded_inputs(root["path"], side=SIDE)
    assert reads == []


def test_refuses_unlabelled_or_unfinished_image_unless_partial(root, reads):
    save_labels(root, pages=("img1", "img2"), done={"img1": True, "img2": False})
    with pytest.raises(P.LabelGuardError, match="img2"):
        P.guarded_inputs(root["path"], side=SIDE)
    assert reads == []
    got = P.guarded_inputs(root["path"], allow_partial=True, side=SIDE)
    assert [im["page_id"] for im in got["images"]] == ["img1"] and got["missing"] == ["img2", "img3"]
    assert reads == ["e19_r1_fake.png"]


def test_refuses_labels_drawn_on_another_image(root, reads):
    save_labels(root, sha_override={"img2": "0" * 64})
    with pytest.raises(P.LabelGuardError, match="another image"):
        P.guarded_inputs(root["path"], side=SIDE)
    assert reads == []


def test_refuses_a_changed_image_before_decoding_it(root, reads):
    save_labels(root)
    p = root["path"] / root["rows"]["img3"]["prepared_file"]
    p.write_bytes(p.read_bytes() + b"\0")
    with pytest.raises(P.LabelGuardError, match="img3|e19_r3"):
        P.guarded_inputs(root["path"], side=SIDE)
    assert reads == []  # every sum is checked before the first image is decoded


def test_refuses_unknown_labeller_and_ambiguous_reference(root, reads):
    save_labels(root, who="Ann Example")
    save_labels(root, who="Bob Example")
    with pytest.raises(P.LabelGuardError, match="several labellers"):
        P.guarded_inputs(root["path"], side=SIDE)
    with pytest.raises(P.LabelGuardError, match="no labels by"):
        P.guarded_inputs(root["path"], labeller="Carol", side=SIDE)
    assert reads == []


def test_cli_has_no_switch_around_the_guard():
    import inspect
    src = inspect.getsource(P.main)
    assert "guarded_inputs(ROOT" in src and "--root" not in src
    assert inspect.signature(P.guarded_inputs).parameters.keys() == {"root", "labeller", "allow_partial", "side"}


# ---------------------------------------------------------------- the guard passes: counts


def test_guard_passes_and_counts_are_right(root, reads):
    save_labels(root, who="Ann Example")
    save_labels(root, who="Bob Example", pages=("img1",))
    got = P.guarded_inputs(root["path"], labeller="Ann Example", side=SIDE)
    assert got["reference"] == "Ann_Example" and len(got["images"]) == 3 and sorted(reads) == sorted(
        f"e19_r{k}_fake.png" for k in (1, 2, 3))
    assert set(got["images"][0]["labels"]) == {"Ann_Example", "Bob_Example"}
    rows = P.count_rows(got, {"set": "x"}, lambda c: c < 128, crop=CROP)
    assert len(rows) == 3 * 4 + 4  # every crop against Ann, img1's crops against Bob too
    df = pd.DataFrame(rows)
    for im in got["images"]:
        lab = im["labels"]["Ann_Example"]
        g = df[(df.page_id == im["page_id"]) & (df.labeller == "Ann_Example")]
        assert g.n_px.sum() == SIDE * SIDE and g.n_valid.sum() == int((lab != 3).sum())
        assert g.n_ref.sum() == int(np.isin(lab, [1, 2]).sum()) and g.n_ref_carbide.sum() == int((lab == 1).sum())
        pred = im["image"] < 128
        assert g.n_inter.sum() == int((pred & np.isin(lab, [1, 2])).sum())


def test_superseded_log_lines_are_reported_not_fatal(root):
    save_labels(root, who="Ann Example")
    masks = {p: root["labels"][p].copy() for p in PAGES}
    masks["img1"][20, 20] = 3
    expected = {p: {"name": root["rows"][p]["page_name"], "sha256": root["rows"][p]["prepared_sha256"],
                    "row": root["rows"][p]["row"], "prepared_file": root["rows"][p]["prepared_file"]} for p in PAGES}
    ex = L.read_export(json.dumps(L.build_export_obj("Ann Example", masks, expected)).encode(), expected=expected,
                       check_files=False, size=(SIDE, SIDE))
    L.write_labels(ex, labels_dir=root["path"] / P.LABELS_REL, sha_log=root["path"] / P.SHA_LOG_REL, root=root["path"], force=True)
    plan = P.plan_inputs(root["path"])
    assert plan["superseded"] and len(plan["images"]) == 3


def test_real_inference_path_with_a_fake_model(root):
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    ev = P._load_script("e15_evaluate")
    save_labels(root)
    got = P.guarded_inputs(root["path"], side=SIDE)

    def model_fn(inp):  # dark = carbide, as a trained model would answer here
        return -8.0 * inp

    rows = P.count_rows(got, {"set": "starter"}, lambda c: ev.predict16(model_fn, c, torch.device("cpu"), 4)[0]
                        .astype(np.float32) > P.THRESHOLD, crop=CROP)
    df = pd.DataFrame(rows)
    assert (df.n_inter / df.n_union.clip(lower=1)).mean() > 0.8


def test_checkpoint_guard_per_set():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    if not (ROOT / "data/processed/index.json").exists():
        pytest.skip("needs data/processed")
    import copy

    import e15_extra_images as ex
    import e16_shells as sh
    from ours.common import LeakageError, resolve_fold
    from reliable_sem.core import Dataset

    ev = P._load_script("e15_evaluate")
    ds = Dataset(ROOT / "data/processed")
    fold = "outer_Q980_0h_WC"
    spec, specimen_of = resolve_fold(ds, fold), {r["roi"]: r["specimen"] for r in ds.regions}
    train = [r["roi"] for r in ds.regions if r["specimen"] != "Q980_0h_WC"]
    extras = [int(i) for i in ex.select_extra(fold).file_id]
    settings = {"starter": {}, "e15": {"e15_extra_file_ids": extras}, "e16": {"e16_shells": copy.deepcopy(sh.SHELL)},
                "e17": {"e15_extra_file_ids": extras, "e16_shells": copy.deepcopy(sh.SHELL), "e17_shells_on_extra": "BSE"}}
    for name, s in settings.items():
        ck = {"fold": fold, "seed": 1, "config": {"training_rois": train}, "settings": s}
        P.check_set_checkpoint(ck, name, fold, 1, spec, specimen_of, ev.check_model)
        for other in settings:
            if other != name:
                with pytest.raises((SystemExit, LeakageError)):
                    P.check_set_checkpoint(ck, other, fold, 1, spec, specimen_of, ev.check_model)
    bad = {"fold": fold, "seed": 1, "config": {"training_rois": train + [spec.predict_rois[0]]}, "settings": {}}
    with pytest.raises(SystemExit):
        P.check_set_checkpoint(bad, "starter", fold, 1, spec, specimen_of, ev.check_model)


# ---------------------------------------------------------------- the scorer


def fake_counts(frac: float, ref: float, n=1000, crop=0, **key) -> dict:
    """One crop: n valid pixels, ref*n labelled, frac*n predicted, the overlap as large as possible."""
    p, r = int(round(frac * n)), int(round(ref * n))
    inter = min(p, r)
    return {**key, "crop": crop, "crop_y": 0, "crop_x": 0, "n_px": n, "n_valid": n, "n_pred_all": p, "n_pred_valid": p,
            "n_ref": r, "n_ref_carbide": r, "n_inter": inter, "n_union": p + r - inter, "n_inter_c": inter,
            "n_union_c": p + r - inter}


def write_fake_predictions(root, design: dict) -> None:
    """design: (set, fold, seed, page) -> predicted fraction; references 0.30 (img1), 0.20 (img2), 0.10 (img3)."""
    refs = {"img1": 0.30, "img2": 0.20, "img3": 0.10}
    rows = []
    for (s, fold, seed, page), f in design.items():
        for crop in range(4):
            rows.append(fake_counts(f, refs[page], crop=crop, set=s, fold=fold, seed=seed, page_id=page,
                                    row=int(page[-1]), labeller="Ann_Example", reference_labeller=True, checkpoint_sha256="x"))
    out = root["path"] / P.OUT_REL
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    base = [fake_counts(refs[p] + 0.05, refs[p], crop=c, method=m, fold=fd, view="bse_high", threshold=0.5,
                        carbide_bright=False, page_id=p, row=int(p[-1]), labeller="Ann_Example", reference_labeller=True)
            for m in ("otsu", "fitted") for fd in P.FOLDS for p in refs for c in range(4)]
    pd.DataFrame(base).to_csv(out / "baselines.csv", index=False)
    pd.DataFrame([{"fold": fd, "training_fraction": 0.25, "training_rois": "a"} for fd in P.FOLDS]).to_csv(
        out / "training_mean.csv", index=False)
    (out / "predict_provenance.json").write_text(json.dumps({"reference_labeller": "Ann_Example", "not_labelled": []}))


def design_with(wrong: dict | None = None, sets=("starter", "e17")) -> dict:
    """Every model right (within 1 pp, ranges 1 pp) unless wrong[(set, fold, page)] = fraction for its 3 seeds."""
    refs = {"img1": 0.30, "img2": 0.20, "img3": 0.10}
    d = {}
    for s in sets:
        for fold in P.FOLDS:
            for seed in P.SEEDS:
                for page, r in refs.items():
                    f = (wrong or {}).get((s, fold, page), r)
                    d[(s, fold, seed, page)] = f + 0.005 * seed
    return d


def test_score_transfers_when_all_right(root, tmp_path):
    save_labels(root)
    write_fake_predictions(root, design_with())
    n = S.score(root["path"], out=tmp_path / "out")
    v = n["verdict_starter_only"]
    assert v["verdict"] == "transfers" and v["wrong_accepts_total"] == 0 and v["mean_error_pp"] < 1.01
    r = pd.read_csv(tmp_path / "out/score_readers.csv")
    assert r.accepted.all() and np.allclose(r.range_pp, 1.0)
    assert n["baselines"]["otsu"]["mean_error_pp"] == pytest.approx(5.0) and n["baselines"]["training_mean"][
        "mean_error_pp"] == pytest.approx(100 * (0.05 + 0.05 + 0.15) / 3)
    assert (tmp_path / "out/summary.md").read_text(encoding="utf-8").count("transfers") >= 2


def test_score_one_wrong_accept_fails_safely_two_fail(root, tmp_path):
    save_labels(root)
    write_fake_predictions(root, design_with({("starter", "outer_AsCast", "img2"): 0.40}))
    n = S.score(root["path"], out=tmp_path / "a")
    v = n["verdict_starter_only"]
    assert v["verdict"] == "fails safely" and v["wrong_accepts_per_reader"] == [1, 0, 0]
    r = pd.read_csv(tmp_path / "a/score_readers.csv").query("set == 'starter' and page_id == 'img2'")
    assert r.accepted.all() and r.wrong_accept.tolist() == [True, False, False]
    nine = pd.read_csv(tmp_path / "a/score_nine.csv").query("set == 'starter' and page_id == 'img2'").iloc[0]
    assert not nine.accepted and not nine.wrong_accept  # the nine models disagree by 20 pp: refused
    write_fake_predictions(root, design_with({("starter", "outer_AsCast", "img2"): 0.40,
                                              ("starter", "outer_Q980_9h_AC", "img3"): 0.30}))
    v = S.score(root["path"], out=tmp_path / "b")["verdict_starter_only"]
    assert v["verdict"] == "fails" and v["wrong_accepts_total"] == 2


def test_score_relative_error_iou_and_unsure_pixels(root, tmp_path):
    save_labels(root)
    write_fake_predictions(root, design_with())
    S.score(root["path"], out=tmp_path / "o")
    img = pd.read_csv(tmp_path / "o/score_images.csv")
    x = img[(img["set"] == "starter") & (img.seed == 2) & (img.page_id == "img3")].iloc[0]
    assert x.relative_error_pct == pytest.approx(10.0) and x.iou == pytest.approx(0.10 / 0.11, rel=1e-3)
    c = pd.DataFrame([fake_counts(0.5, 0.25, n=0, crop=0), fake_counts(0.5, 0.25, n=100, crop=1)])
    c[["set", "fold", "seed", "page_id", "row", "labeller"]] = ["s", "f", 0, "p", 1, "a"]
    t = S.image_table(c, S.IMAGE_KEYS)
    assert t.crops.iloc[0] == 1 and t.fraction.iloc[0] == pytest.approx(0.5)  # a crop without valid pixels is left out
