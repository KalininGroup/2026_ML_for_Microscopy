"""python -m pytest -q tests     Needs no screen. The tests on measured files use examples/measured_GaAs_FluCam_300kV, or the folder that KIKUCHIALIGN_DATA names."""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import tifffile

from kikuchialign.app import engine as E
from kikuchialign.digital_twin.diffraction_simulator import PatternSettings, simulate
from kikuchialign.optics.detector_projection import Camera

DATA = Path(os.environ.get("KIKUCHIALIGN_DATA") or ROOT / "examples" / "measured_GaAs_FluCam_300kV")
real = pytest.mark.skipif(not (DATA / "23.30.01 FluCam -267 +183 no haadf.emi").is_file(), reason="the measured FluCam files are missing")
UNKNOWN = DATA / ("unknown_tilt" if (DATA / "unknown_tilt").is_dir() else "Unknown")
SCAN = DATA / "22.39.07 Scanning Acquire -308 +288_0001.emi"
scans = pytest.mark.skipif(not SCAN.is_file(), reason="the scanning images are not in the repository (33 MB each)")
CR = E.Crystal(ROOT / "crystals" / "GaAs.cif")
TRUE = Camera(0.39, 200.0, np.radians(35), True)
ON = np.radians([2.0, -3.0])
Z = CR.direction((0, 1, 1)); X = np.cross(Z, CR.direction((1, 0, 0))); X /= np.linalg.norm(X)
U = E.STAGE.R(*ON).T @ np.array([X, np.cross(Z, X), Z])


def pattern(a, b, f, shape=(512, 512), k=1):
    img = simulate(CR, E.STAGE.R(*np.radians([a, b])) @ U, TRUE, PatternSettings(shape=shape, beam_xy=(shape[1] / 2 + 3, shape[0] / 2 - 4)), np.random.default_rng(1))
    tifffile.imwrite(f, np.kron(img, np.ones((k, k), int)).astype(np.uint16))
    return f


def row(a, b, tmp):
    q = E.load(pattern(a, b, tmp / f"p alpha_{a:+.2f}_beta_{b:+.2f}.tif"))
    m = E.measure(q, E.detect(q), 0.39, 200.0, None, CR)
    d = m.pole.displacement * q.bin
    return dict(alpha=q.stage["alpha"].value, beta=q.stage["beta"].value, dx=d[0], dy=d[1], per_px=0.39, kv=200.0, shape=[512, 512], file=q.path.name)


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    t = tmp_path_factory.mktemp("rows")
    return [row(a, b, t) for a, b in ((2, -3), (4, -3), (0, -3), (5, -3), (2, -1), (2, -6))]


@pytest.mark.parametrize("name,ab", [("23.14.35 FluCam-526 +288", (-5.26, 2.88)), ("23.18.35 FluCam -791 329 no haadf", (-7.91, 3.29)), ("FluCam CCD -162+202", (-1.62, 2.02)),
                                     ("GaAs_011_001_alpha_+2.257_beta_+4.538", (2.257, 4.538)),
                                     ("GaAs_001_001_zoneAlpha_+2.525_zoneBeta_-10.663_alpha_+4.027_beta_-10.365_dAlpha_+1.502_dBeta_+0.298", (4.027, -10.365)), ("23.33.54 FluCam UNKNOWN", None), ("Acquire HAADF 221756 00", None), ("CBED_000001", None),
                                     ("23.29.09 FluCam 00", None)])
def test_angles_in_name(name, ab):
    assert E.angles_in_name(name) == ab


def test_full_calibration_and_answer(rows, tmp_path):
    r = E.calibrate_camera(rows, "t")
    assert r["known"] and r["profile"]["cases"][0]["mirrored"] and abs(r["profile"]["cases"][0]["rotation_deg"] - 35) < 1
    q = E.load(pattern(-1, 1, tmp_path / "new.tif"))
    m = E.measure(q, E.detect(q), 0.39, 200.0, r["profile"], CR, dict(alpha=-1, beta=1))
    assert len(m.cases) == 1 and np.allclose(np.degrees([m.cases[0].result.alpha, m.cases[0].result.beta]), [2, -3], atol=0.12)
    z = E.other_zones(m.cases[0], CR, (1, 1, 1), dict(alpha=-1, beta=1), E.limits_from(80, 80))
    best = min(z, key=lambda t: t["away"])                          # the true direction of that zone must end on the beam
    assert best["ok"] and min(np.degrees(np.arccos(np.clip((E.STAGE.R(*np.radians([best["alpha"], best["beta"]])) @ U @ CR.direction(v))[2], -1, 1))) for v in CR.zone_family((1, 1, 1))) < 0.4


def test_alpha_only_gives_two_answers_and_one_beta_step_decides(rows):
    r = E.calibrate_camera(rows[:4], "t")
    assert not r["known"] and len(r["profile"]["cases"]) == 2
    d = E.decide_mirror([rows[1], rows[5]], r["profile"])
    assert d["decided"] and d["label"] == "Camera mirrored" and len(d["profile"]["cases"]) == 1
    with pytest.raises(ValueError):
        E.decide_mirror(rows[:2], r["profile"])                      # beta unchanged


def test_two_spots_do_not_decide_the_mirror(rows):
    p = E.calibrate_camera(rows[:4], "t")["profile"]
    assert not E.decide_mirror([rows[1], dict(rows[5], dx=rows[5]["dx"] + 60, dy=rows[5]["dy"] + 40)], p)["decided"]


def test_large_image_and_hand_setting(tmp_path):
    f = pattern(0, 0, tmp_path / "big.tif", k=4)                       # 2048 px
    q = E.load(f)
    d = E.detect(q)
    m = E.measure(q, d, 0.39 / 4, 200.0, None, CR)
    assert q.bin > 1 and abs(m.total - np.degrees(np.arccos((E.STAGE.R(0, 0) @ U @ Z)[2]))) < 0.15
    assert np.allclose(q.from_image(q.to_image([100.0, 50.0])), [100, 50])
    h = E.measure(q, d, 0.39 / 4, 200.0, None, CR, pick=E.pole_at(d, m.pole.xy + d.beam + [1, -1]))
    assert h.by_hand and np.hypot(*(h.pole.xy - m.pole.xy)) < 1.5


def test_copies_of_one_image_are_not_a_calibration(rows):
    with pytest.raises(ValueError, match="2 different tilts"):
        E.calibrate_camera([rows[0], dict(rows[0]), rows[1]], "t")
    p = E.calibrate_camera(rows[:3], "t")["profile"]
    assert p["sigma_rotation_deg"] > 0.05                                # never "perfect"


@real
def test_the_better_camera_is_chosen():
    q, P = E.load(DATA / "23.30.01 FluCam -267 +183 no haadf.emi"), E.load_profiles()
    good = next(p for p in P.values() if p["n_tilts"] == 6)
    weak = {k: v for k, v in good.items() if k != "n_tilts"}              # as saved by the first version of this program
    assert E.guess_profile(q, {"a weak one": weak, "good": good}) is good
    decided = dict(good, beta_known=True, n_tilts=3)
    assert E.guess_profile(q, {"good": good, "decided": decided}) is decided


@real
def test_every_flucam_file_gets_the_flucam_camera():
    P = E.load_profiles()
    for f in [*DATA.rglob("*FluCam*.emi"), *DATA.rglob("*FluCam*.tif")]:
        q = E.load(f)
        if q.per_px:
            assert E.guess_profile(q, P)["kv"] == 300, f.name


def test_log_of_the_first_version_still_works(tmp_path):
    f = tmp_path / "log.csv"
    f.write_text("saved,file,alpha_deg,beta_deg,x_um,y_um,z_um,kv\n", encoding="utf-8-sig")
    E.append_log([dict(saved="now", file="a", alpha_deg=1, beta_deg=2, kv=300, case="x")], f)
    assert list(csv.DictReader(open(f, encoding="utf-8-sig")))[0]["kv"] == "300"


# ------------------------------------------------------------------ real files
@real
@scans
def test_scanning_emi_gives_everything():
    q = E.load(SCAN)
    assert {k: v.value for k, v in q.stage.items()} == dict(alpha=-3.08, beta=2.88) and q.kv.value == 300 and q.pattern.is_diffraction is False


@real
@scans
def test_unknown_pattern_same_as_report():
    q = E.load(UNKNOWN / "23.33.54 FluCam UNKNOWN.emi")
    assert q.stage == {} and q.nearest["gap_s"] == 88
    p = E.guess_profile(q, E.load_profiles())
    m = E.measure(q, E.detect(q, 30.4), q.per_px.value, 300.0, p, CR, q.nearest["stage"])
    a = [np.degrees([c.result.alpha, c.result.beta]) for c in m.cases]
    assert [c.camera.mirrored for c in m.cases] == [False, True] and np.allclose(a, [[-3.10, 1.86], [-3.10, 8.26]], atol=0.03)


@real
@scans
def test_tilt_from_other_files(win):
    win.load(DATA / "23.30.01 FluCam -267 +183 no haadf.emi"); win.wait()
    assert win.stage() == dict(alpha=-2.67, beta=1.83) and not win.suggest.isVisible()
    win.load(UNKNOWN / "23.33.54 FluCam UNKNOWN.emi"); win.wait()
    assert win.suggest.isVisible() and win.stage() == dict(alpha=None, beta=None)
    win.suggest.click()
    assert win.stage() == dict(alpha=1.15, beta=5.06)


# ------------------------------------------------------------------ the window
@pytest.fixture()
def win(tmp_path, monkeypatch):
    from kikuchialign.app import window as W
    from main import make_app
    from PySide6.QtCore import QSettings
    monkeypatch.setattr(W, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    monkeypatch.setattr(W, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *a: pytest.fail(str(a[1:])))
    app = make_app()
    w = W.Window()
    w.show()

    def wait(t=40):
        e = time.time() + t
        while w.tasks and time.time() < e:
            app.processEvents(); time.sleep(.005)
        assert not w.tasks
        for _ in range(5):
            app.processEvents()
    w.wait = wait
    yield w
    w.close()


def stage_is(w, a, b):
    """A pattern whose file holds no alpha and beta, as if its name had told them."""
    w.f["alpha"].set(a, "test"); w.f["beta"].set(b, "test"); w.measure()


def type_in(w, k, text):
    w.f[k].box.setText(text); w.f[k].box.editingFinished.emit()


def test_window_by_typing_everything(win, tmp_path, rows):
    prof = dict(E.calibrate_camera(rows, "Test camera")["profile"], kv=200.0)
    win.load(pattern(-1, 1, tmp_path / "plain.tif"))
    assert win.m is None and win.f["scale"].value() is None and win.f["scale"].isVisible() and win.f["kv"].isVisible()      # the file says neither
    type_in(win, "kv", "200"); type_in(win, "scale", "0,39"); win.wait()
    assert win.m.cases == [] and win.m.total > 0                                   # not the FluCam: only the total angle
    win.profiles["Test camera"] = prof
    win.start_detect(); win.wait()
    assert win.m.cases[0].result is None
    assert "No alpha and beta" in win.hint.text()
    stage_is(win, -1, 1)
    r = win.m.cases[0].result
    assert np.allclose(np.degrees([r.alpha, r.beta]), [2, -3], atol=0.12)
    type_in(win, "scale", "abc")
    assert win.m is None and win.f["scale"].box.property("bad")
    type_in(win, "scale", "0.39"); win.wait()
    win.picking = "pole"; win.picked(300, 200)
    assert win.m.by_hand
    win.picking = "beam"; win.picked(260, 250); win.wait()
    assert win.det.beam_by_hand
    win.automatic(); win.wait()
    assert not win.m.by_hand and not win.det.beam_by_hand
    win.save()
    got = list(csv.DictReader(open(tmp_path / "results" / "log.csv", encoding="utf-8-sig")))
    assert len(got) == 1 and abs(float(got[0]["set_alpha_deg"]) - 2) < 0.15 and len(list((tmp_path / "results").glob("*.png"))) == 1
    win.tabs.setCurrentIndex(1)
    assert win.zones.rows and win.zones.table.rowCount() == len(win.zones.rows)
    win.zones.zone.setCurrentText("rubbish")
    assert not win.zones.rows and win.zones.info.text()
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Align", "Other zone axes", "Digital twin"]


def test_only_the_last_opened_image_counts(win, tmp_path):
    a, b = pattern(0, 0, tmp_path / "a alpha_0_beta_0.tif"), pattern(1, -2, tmp_path / "b alpha_1_beta_-2.tif")
    win.load(a); type_in(win, "kv", "200"); type_in(win, "scale", "0.39")
    win.load(b); type_in(win, "kv", "200"); type_in(win, "scale", "0.39"); win.wait()
    true = np.degrees(np.arccos((E.STAGE.R(*np.radians([1, -2])) @ U @ Z)[2]))
    assert win.q.path == b and abs(win.m.total - true) < 0.15


@real
def test_same_band_same_name_in_every_image():
    cr, prof, seen = CR, E.load_profiles(), []
    for n in ("22.44.39 FluCam -308 +288 no aperture.emi", "23.14.35 FluCam-526 +288.emi", "23.25.00 FluCam -162 +202.emi", "23.30.01 FluCam -267 +183 no haadf.emi"):
        q = E.load(DATA / n)
        p = E.guess_profile(q, prof)
        m = E.measure(q, E.detect(q), q.per_px.value, 300, p, cr)
        assert m.zone == (0, 1, 1) and all(h is None or h[1] + h[2] == 0 for h in m.hkl)      # zone law
        seen.append({r["hkl"]: r["angle"] for r in E.band_list(m, cr)})
    for h in ((4, 0, 0), (0, 2, -2), (1, 1, -1), (1, -1, 1)):
        a = [s[h] for s in seen if h in s]
        assert len(a) >= 3 and max(a) - min(a) < 4, (h, a)


def test_enhanced_view_does_not_block(win, tmp_path):
    f = pattern(0, 0, tmp_path / "e alpha_0_beta_0.tif")
    win.load(f)
    t = time.perf_counter()
    win.t_enh.setChecked(True); win.draw_image()
    assert time.perf_counter() - t < 0.3 and win.q.path not in win.enhanced          # returns at once, the work goes on behind
    win.wait()
    first = win.enhanced[win.q.path]
    assert first.shape == (1024, 1024)
    win.load(f); win.draw_image()
    assert win.enhanced[win.q.path] is first and not win.enhancing


def test_buttons_react_to_the_mouse(win, tmp_path, rows):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    press = lambda b: QTest.mouseClick(b, Qt.LeftButton)
    win.show()
    win.load(pattern(-1, 1, tmp_path / "m alpha_-1_beta_1.tif"))
    type_in(win, "kv", "200"); type_in(win, "scale", "0.39"); win.wait()
    assert win.m and win.m.pole is not None
    count = lambda: len(win.view.scene().items())
    n = count(); press(win.t_bands)
    assert not win.t_bands.isChecked() and count() < n
    press(win.t_bands)
    assert count() == n
    press(win.t_names)
    assert count() < n
    before = win.view.grab().toImage()
    press(win.t_enh); win.wait()
    assert win.t_enh.isChecked() and win.view.grab().toImage() != before
    press(win.b_pole)
    assert win.picking == "pole"
    press(win.b_pole)
    assert win.picking is None
    press(win.b_beam)
    assert win.picking == "beam"
    win.picked(260, 250); win.wait()
    assert win.det.beam_by_hand
    press(win.b_auto); win.wait()
    assert not win.det.beam_by_hand


def test_flucam_and_the_200kv_simulation_are_known(win, tmp_path):
    import json as J
    assert [p["kv"] for p in win.profiles.values()] == [300.0, 200.0] and not hasattr(win, "camera")
    sim = list(win.profiles.values())[1]
    ask = lambda **k: E.guess_profile(E.load(_tif(tmp_path, J.dumps(dict(voltage_kV=200.0, reciprocal_sampling_inv_nm=0.390625, **k)))), win.profiles)
    assert ask(material="GaAs") is sim and ask() is None                     # never for an image that is not marked as simulated


def _tif(folder, text):
    import tifffile
    tifffile.imwrite(folder / "x.tif", np.zeros((512, 512), np.uint16), description=text, metadata=None)
    return folder / "x.tif"


@real
def test_flucam_is_used_without_asking(win):
    win.load(DATA / "23.30.01 FluCam -267 +183 no haadf.emi"); win.wait()
    assert win.profile()["kv"] == 300 and len(win.m.cases) == 2
    type_in(win, "kv", "200"); win.wait()
    assert win.profile() is None and win.m.cases == []
    type_in(win, "kv", "300"); win.wait()
    assert len(win.m.cases) == 2


@pytest.mark.parametrize("mirrored", [False, True])
def test_twin_images_give_the_hidden_tilt(tmp_path, mirrored):
    from kikuchialign.app import twin as T
    P = next(iter(E.load_profiles().values()))
    t = T.Twin(CR, P, 4, mirrored, seed=3, folder=tmp_path / "t")
    f = t.save()
    q = E.load(f)
    assert not any("true" in str(v).lower() for v in q.pattern.metadata.values()) and E.guess_profile(q, {"f": P}) is P
    m, true = T.find_angles(f, P, CR), t.truth()
    r = next(c.result for c in m.cases if c.camera.mirrored == mirrored)
    assert np.hypot(np.degrees(r.alpha) - true["on_axis_alpha"], np.degrees(r.beta) - true["on_axis_beta"]) < 0.2
    out = T.run_loop(t)
    assert out["status"] == "aligned" and out["final"] < 0.3
    with pytest.raises(ValueError):
        t.go(40, 0)


def needs_node():
    from kikuchialign.app import twin as T
    try:
        T.node()
    except RuntimeError:
        pytest.skip("Node.js is not installed")


@pytest.mark.parametrize("crystal", ["GaAs", "Si"])
def test_temview_gives_the_hidden_tilt_and_names(tmp_path, crystal):
    from kikuchialign.app import twin as T
    needs_node()
    cr = E.Crystal(ROOT / "crystals" / f"{crystal}.cif")
    for seed, off in ((1, 1.0), (2, 2.4), (3, 3.7), (4, 5.0)):
        t = T.TemViewTwin(cr, off_axis=off, seed=seed, folder=tmp_path / f"{crystal}{seed}")
        m, true = T.find_angles(t.save(), t.profile, cr), t.truth()
        r = m.cases[0].result
        assert not m.problem and np.hypot(np.degrees(r.alpha) - true["on_axis_alpha"], np.degrees(r.beta) - true["on_axis_beta"]) < 0.3
        assert m.zone == (0, 1, 1)
        assert off > 3 or {(0, 2, -2), (1, 1, -1), (1, -1, 1)} <= {h for h in m.hkl if h}      # further out not every plane is in the picture
    out = T.run_loop(t)
    assert out["status"] == "aligned" and out["final"] < 0.2


def test_temview_far_from_the_axis_is_not_trusted(tmp_path):
    from kikuchialign.app import twin as T
    needs_node()
    bad = []
    for seed in range(5):
        t = T.TemViewTwin(CR, off_axis=8.0 + seed, seed=seed, folder=tmp_path / str(seed))
        m, true = T.find_angles(t.save(), t.profile, CR), t.truth()
        if m.pole is not None and not m.problem:
            r = m.cases[0].result
            e = np.hypot(np.degrees(r.alpha) - true["on_axis_alpha"], np.degrees(r.beta) - true["on_axis_beta"])
            if e > 0.15 + 4 * max(m.cases[0].sigma):
                bad.append((seed, e))
    assert not bad


def test_no_axis_means_no_guess():
    q = E.Loaded.__new__(E.Loaded)
    q.pattern, q.bin = type("P", (), {"metadata": {"pattern": "LACBED"}})(), 1
    y, x = np.indices((512, 512)) - 255.5
    q.img = np.random.default_rng(0).poisson(np.where(np.hypot(x, y) < 228, 300, 2)).astype(np.float32)
    d = E.detect(q, None, None, CR, 0.155, 300.0)
    assert not d.poles and not d.bands and "No zone axis" in E.measure(q, d, 0.155, 300.0, None, CR).problem


@pytest.mark.parametrize("source", [0, 1])
def test_twin_in_the_window(win, tmp_path, monkeypatch, source):
    from kikuchialign.app import twin as T
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    monkeypatch.setattr(T, "IMAGES", tmp_path / "twin_images")
    press = lambda b: (QTest.mouseClick(b, Qt.LeftButton), win.wait())
    if source == 0:
        needs_node()
    win.twin.kind.setCurrentIndex(source)
    win.tabs.setCurrentWidget(win.twin)
    press(win.twin.b_new)
    win.twin.mat.setCurrentText("Al"); press(win.twin.b_new)
    press(win.twin.b_align)
    assert win.crystal.currentText() == "Al" and not win.f["kv"].isVisible() and not win.f["scale"].isVisible()
    n = len(win.m.cases)
    assert win.tabs.currentIndex() == 0 and win.q.path == win.twin.last and win.m.total > 1.5 and n == (1, 2)[source]
    i = min(range(n), key=lambda k: abs(np.degrees(win.m.cases[k].result.beta) - win.twin.twin.truth()["on_axis_beta"]))
    here = [b for b in win.findChildren(QPushButton) if b.text() == "Move the twin here" and b.isVisible()]
    assert len(here) == n
    press(here[i])
    assert win.q.path == win.twin.last and win.twin.twin.n == 2 and win.m.total < 0.3
    win.tabs.setCurrentWidget(win.twin)
    win.twin.number.setValue(3); press(win.twin.b_series)
    assert win.list.count() == 5
    press(win.twin.b_new); press(win.twin.b_run)
    assert "On the zone axis" in win.twin.log.toPlainText()


def test_typing_needs_no_enter_and_left_column_is_only_in_align(win, tmp_path):
    from PySide6.QtTest import QTest
    win.load(pattern(0, 0, tmp_path / "a.tif")); type_in(win, "kv", "200"); type_in(win, "scale", "0.39"); win.wait()
    win.f["scale"].box.clear(); win.f["scale"].box.setFocus()
    QTest.keyClicks(win.f["scale"].box, "0.41")
    QTest.qWait(700); win.wait()
    assert win.f["scale"].src.text() == "typed" and win.f["scale"].value() == 0.41
    for i in (1, 2):
        win.tabs.setCurrentIndex(i)
        assert not win.list.isVisible() and not win.crystal.isVisible()
    win.tabs.setCurrentIndex(0)
    assert win.list.isVisible()


def test_alpha_and_beta_cannot_be_typed(win, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    for name, a in (("a.tif", None), ("a alpha_1.5_beta_-2.tif", 1.5)):
        win.load(pattern(0, 0, tmp_path / name)); win.wait()
        box = win.f["alpha"].box
        QTest.mouseClick(box, Qt.LeftButton); QTest.keyClicks(box, "7"); QTest.keyClick(box, Qt.Key_Backspace); QTest.qWait(600)
        assert win.stage()["alpha"] == a and not box.hasFocus()


CIF = """data_x
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M '{g}'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Sr1 0 0 0
Ti1 0.5 0.5 0.5
O1 0.5 0.5 0
"""


def test_own_cif_file(win, tmp_path, monkeypatch):
    from kikuchialign.app import window as W
    monkeypatch.setattr(E, "CRYSTALS", tmp_path / "crystals")
    said = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *a: said.append(a[2]))
    n, f = win.crystal.count(), tmp_path / "SrTiO3 mine.CIF"
    f.write_text(CIF.format(a=3.905, g="P m -3 m"), encoding="utf-8-sig")
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *a: (str(f), ""))
    win.load(pattern(0, 0, tmp_path / "a alpha_0_beta_0.tif")); win.wait()
    for _ in range(2):                                                # the second time nothing is added
        win.b_cif.click(); win.wait()
        assert win.crystal.currentText() == "SrTiO3 mine" and win.crystal.count() == n + 1 and win.get_crystal().is_cubic
    assert win.twin.mat.findText("SrTiO3 mine") >= 0 and (tmp_path / "crystals" / "SrTiO3 mine.cif").is_file() and not said
    f.write_text(CIF.format(a=4.2, g="P m -3 m"))                     # another crystal, same name: the first one is kept
    win.add_cif(f); win.wait()
    assert "another crystal" in said.pop() and "3.905" in (tmp_path / "crystals" / "SrTiO3 mine.cif").read_text()
    for name, text, why in (("a", "hello", "not a readable"), ("b", "data_x\n_entry.id 1", "no atom positions"), ("c", CIF.format(a=4, g="rubbish"), "space group"), ("d", CIF.format(a=40, g="P 1"), "too large")):
        g = tmp_path / f"{name}.cif"
        g.write_text(text)
        win.add_cif(g); win.wait()
        assert why in said.pop() and not (tmp_path / "crystals" / g.name).exists() and win.b_cif.isEnabled()
    g.write_text(CIF.format(a=3.9, g="P 1"))
    win.add_cif(g); win.wait()
    assert "no symmetry" in win.statusBar().currentMessage() and win.twin.mat.findText("d") < 0
    (tmp_path / "crystals" / "broken.cif").write_text("hello")        # put there by hand: skipped
    assert [W.crystal_box(c).count() for c in (False, True)] == [2, 1]


def test_large_cell_is_quick(tmp_path):
    """A garnet like YAG has 1885 band planes. With all of them one pattern took minutes."""
    from kikuchialign.app import twin as T
    f = tmp_path / "garnet.cif"
    f.write_text(CIF.format(a=12.0, g="I a -3 d").split("Sr1")[0] + "Al1 0 0 0\nAl2 0.375 0 0.25\nY1 0.125 0 0.25\nO1 -0.03 0.05 0.149\n")
    cr = E.Crystal(f)
    P = next(iter(E.load_profiles().values()))
    t = T.Twin(cr, P, 4, False, seed=2, folder=tmp_path / "t")
    f = t.save()
    start = time.time()
    m, true = T.find_angles(f, P, cr), t.truth()
    r = m.cases[0].result
    assert time.time() - start < 15 and m.zone == (0, 1, 1)
    assert np.allclose(np.degrees([r.alpha, r.beta]), [true["on_axis_alpha"], true["on_axis_beta"]], atol=0.15)


def test_holder_limits(win, tmp_path, rows):
    from kikuchialign.app import window as W
    win.load(pattern(0, 0, tmp_path / "a alpha_0_beta_0.tif"))
    win.profiles["Test camera"] = dict(E.calibrate_camera(rows, "Test camera")["profile"], kv=200.0)
    type_in(win, "kv", "200"); type_in(win, "scale", "0.39"); win.wait()
    assert win.m.cases[0].result.status == "ok"                       # at alpha 2, beta -3
    win.tabs.setCurrentWidget(win.zones)
    z = win.zones
    assert z.reach() == (30, 30)
    before = sum(r["ok"] for r in z.rows)
    z.lim["alpha"].setValue(70); z.lim["beta"].setValue(70)
    assert sum(r["ok"] for r in z.rows) > before and z.map.lim == (70, 70)
    z.lim["beta"].setValue(1)
    assert all(abs(r["beta"]) <= 1.001 for r in z.rows if r["ok"])
    from PySide6.QtTest import QTest
    QTest.qWait(500)
    assert win.m.cases[0].result.status != "ok"                       # the Align tab uses the same limits
    assert W.ZonesTab(win).reach() == (70, 1)                         # remembered


def test_the_zone_axis_near_the_beam_is_preferred():
    """A well seen neighbour 16 degrees away must not win against the zone axis beside the beam."""
    from kikuchialign.diffraction.band_detection import Band
    q = E.Loaded.__new__(E.Loaded)
    q.pattern, q.bin, q.img = type("P", (), {"metadata": {}})(), 1, np.zeros((512, 512), np.float32)
    bands = []
    for p0, n in ((np.array([55.0, -12.0]), 3), (np.array([-250.0, 163.0]), 6)):
        for t in np.linspace(0, np.pi, n, endpoint=False) + 0.2:
            bands.append(Band(t, float(p0 @ [np.cos(t), np.sin(t)]), 20.0, 10.0, np.diag([1e-6, 0.25])))
    poles = E.find_poles(bands, (512, 512), np.array([256.0, 256.0]))
    m = E.measure(q, E.Detection(np.array([256.0, 256.0]), 0.3, bands, poles), 0.39, 200.0)
    assert np.hypot(*poles[0].xy) > 250 and np.hypot(*m.pole.xy) < 70
