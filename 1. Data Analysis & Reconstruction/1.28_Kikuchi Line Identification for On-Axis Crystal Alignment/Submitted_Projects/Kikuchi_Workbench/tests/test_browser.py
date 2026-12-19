"""The page in a real browser (headless Chrome or Edge): its modules, parity with the engine, and the way a user takes."""

import csv
import json

import numpy as np
import pytest

from cdp_browser import Browser, find_browser
from conftest import HERE, WORKBENCH, frame_file
from workbench import bandmodel, fitting, server, stage
from workbench.calibration import CAL
from workbench.compare import SMOOTH, STRONG, Placement
from workbench.optics import VOLTAGE_V

pytestmark = [pytest.mark.browser, pytest.mark.skipif(find_browser() is None, reason="needs Chrome or Edge")]
EXAMPLES, FIXTURES = WORKBENCH / "examples", HERE / "fixtures"
CIFS = {f.name: f.read_text(encoding="utf-8") for f in [*EXAMPLES.glob("*.cif"), *FIXTURES.glob("*.cif")]}


class Page:
    """The program's page, with the few actions that the tests need."""

    def __init__(self, url: str, downloads):
        self.url, self.downloads = url, downloads
        self.browser = Browser(find_browser(), 1500, 1250)
        self.js, self.wait = self.browser.evaluate, self.browser.wait_for
        self.browser.send("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})

    def open(self):
        self.browser.navigate(self.url)
        self.wait("document.body.dataset.ready === 'yes'")

    def text(self, name: str) -> str:
        return self.js(f"document.getElementById({json.dumps(name)}).innerText")

    def words(self, name: str) -> str:
        """The text with every run of white space as one blank, so that the layout does not matter."""
        return " ".join(self.text(name).split())

    def shown(self, name: str) -> bool:
        return self.js(f"document.getElementById({json.dumps(name)}).offsetParent !== null")

    def click(self, name: str):
        self.js(f"document.getElementById({json.dumps(name)}).click()")

    def choose(self, name: str, value: str):
        """Click a radio button, or set a select."""
        self.js(f"""(() => {{ const radio = document.querySelector('input[name="{name}"][value="{value}"]');
            if (radio) radio.click(); else {{ const s = document.getElementById('{name}'); s.value = '{value}'; s.dispatchEvent(new Event('change')); }} }})()""")

    def picture(self, canvas: str) -> str:
        return self.js(f"document.getElementById('{canvas}').toDataURL()")

    def measure(self, path) -> str:
        self.js("document.body.dataset.measured = ''")
        self.browser.set_files("#file", [str(path)])
        return self.wait("['accepted', 'refused', 'error'].find((s) => s === document.body.dataset.measured)", 120)

    def load_cif(self, path) -> str:
        self.js("document.body.dataset.structure = ''")
        self.browser.set_files("#cif-file", [str(path)])
        return self.wait("['loaded', 'error'].find((s) => s === document.body.dataset.structure)")

    def compare(self, action=None) -> dict | None:
        """Run an action and return the comparison that follows; None if the page shows an error instead."""
        self.js("document.body.dataset.compare = ''")
        (action or (lambda: self.js("KV.compare.reset()")))()
        self.wait("['done', 'error'].includes(document.body.dataset.compare)", 120)
        return self.js("(() => { const { answer, placed, place } = KV.compare.state; return answer && { placed, place, verdict: answer.verdict, correction: answer.correction, moved: answer.moved_px }; })()")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    program = server.Server()
    p = Page(program.url, tmp_path_factory.mktemp("downloads"))
    try:
        p.open()
        yield p
        assert not p.browser.console_problems()
        foreign = [u for u in p.browser.requested_urls() if not u.startswith((program.url, "data:", "blob:" + program.url))]
        assert not foreign, "the page must not contact any other server"
    finally:
        p.browser.close()
        program.stop()


@pytest.fixture(scope="module")
def measured(page):
    """The example pattern analysed, with the supplied GaAs.cif as theory and the Compare page open."""
    page.open()
    page.click("example-pattern")
    page.wait("document.body.dataset.measured === 'accepted'", 120)
    page.wait("Boolean(KV.measured.state.cross)", 120)
    assert page.load_cif(EXAMPLES / "GaAs_supplied.cif") == "loaded"
    page.first = page.compare(lambda: page.click("to-compare"))
    return page


def type_axis(page, u: int, v: int, w: int):
    """Type another zone axis into the placement form."""
    page.js(f"""(() => {{ for (const [id, v] of [['p-u', {u}], ['p-v', {v}], ['p-w', {w}]]) document.getElementById(id).value = v;
        document.getElementById('p-w').dispatchEvent(new Event('input')); }})()""")


def exported(page, stem: str, picture: bool = True):
    """Save the comparison as the user does: the rows of the CSV file, and the PNG file if it was asked for."""
    files = [page.downloads / f"{stem}{ending}" for ending in ((".csv", ".png") if picture else (".csv",))]
    for file in files:
        file.unlink(missing_ok=True)
    for name in ("save-csv", "save-png")[:len(files)]:
        page.click(name)
    for _ in range(100):
        if all(file.exists() for file in files):
            break
        page.browser.pump(0.1)
    return list(csv.reader(files[0].read_text(encoding="utf-8-sig").splitlines())), files[-1]


# --- Modules --------------------------------------------------------------------------------------------


def test_modules_of_the_page(page):
    code = (HERE / "unit.js").read_text(encoding="utf-8")
    results = page.js(f"({code.rstrip()})({json.dumps(CIFS)})", await_promise=True)
    assert len(results) == code.count("\n  test('") and not [r for r in results if r["error"]]


@pytest.mark.parametrize("name", ["GaAs_supplied.cif", "AlGaAs_x0.30_F-43m.cif", "gaas_primitive_rhombohedral.cif", "hexagonal_sio2.cif", "triclinic.cif"])
@pytest.mark.parametrize("uvw, pole, rotation, scale, volts", [((1, 1, 0), (291.9, 192.5), 8.28, 1.0, VOLTAGE_V), ((2, -1, 1), (180.0, 330.0), -117.0, 1.04, 200e3)])
def test_page_draws_the_bands_where_the_engine_puts_them(page, name, uvw, pole, rotation, scale, volts):
    """The page calculates lines in JavaScript, the server images in Python; both must be the same theory."""
    centre = (257.8, 256.2)
    place = dict(uvw=uvw, pole=pole, rotation=rotation, scale=scale, kV=volts / 1e3, centre=centre, e1=CAL.pattern.e1, e2=CAL.pattern.e2)
    drawn = page.js(f"""(() => {{ const T = KV.theory, s = KV.cif.read({json.dumps(CIFS[name])}), place = {json.dumps(place)}, bands = T.bands(s, 1.0), det = T.detector(place);
        return {{ crystal: T.forServer(s), matrix: det.M, turn: T.orientation(s.lattice, place, det), bands: bands.map((b) => [b.hkl, b.strength, b.d]),
          lines: T.project(s, bands.slice(0, 40), place, KV.FRAME, () => 0.005).filter((c) => c.center.length).map((c) => [c.band.hkl, c.center[0]]) }}; }})()""")
    crystal, theory = server.read_crystal(drawn["crystal"]), Placement(uvw, pole, rotation, scale, volts)
    assert np.allclose(drawn["matrix"], theory.geometry.matrix, rtol=1e-9)
    turn = fitting.orientation(fitting.theory_frame(crystal, uvw), theory.geometry, centre, pole)
    assert np.allclose(drawn["turn"], turn, atol=1e-9)
    library = bandmodel.library(crystal, volts)
    strength = dict(zip(library.rows, library.strength))
    assert {tuple(hkl) for hkl, *_ in drawn["bands"]} == set(library.rows)
    for hkl, value, d in drawn["bands"]:
        assert value == pytest.approx(strength[tuple(hkl)], rel=1e-6, abs=1e-9) and d == pytest.approx(crystal.d_spacing(hkl), rel=1e-9)
    assert len(drawn["lines"]) >= 5
    for hkl, points in drawn["lines"]:
        normal, rho = fitting.centreline(crystal.normal(hkl), turn, theory.geometry, centre)
        assert np.abs(np.array(points) @ normal - rho).max() < 1e-6, hkl


# --- Measure, load a CIF, overlay, compare ------------------------------------------------------------------


def test_measurement_is_shown_with_its_cross_check(measured):
    report = measured.js("KV.measured.state.data.report")
    assert (report["d_alpha"], report["d_beta"]) == pytest.approx((2.484, -2.046), abs=0.005)
    measured.js("KV.app.showTab('measured')")
    assert f"+{report['d_alpha']:.3f}°" in measured.text("verdict") and "sign assumed" in measured.text("verdict")
    assert report["tilt_deg"] == pytest.approx(3.218, abs=0.005) and f"Tilt {report['tilt_deg']:.3f}° between the beam and the zone axis [1 1 0]" in measured.words("verdict")
    assert measured.text("methods").count("agrees") == 2 and "[1 1 0]" in measured.text("nearby")
    measured.js("KV.app.showTab('compare')")


def test_image_and_cif_give_the_tilts(measured):
    """The purpose of the program: load an image and a CIF, read alpha, beta and the tilt off the zone axis."""
    first, report = measured.first, measured.js("KV.measured.state.data.report")
    assert first["verdict"]["result"] == "match" and first["verdict"]["strong_matched"] == first["verdict"]["strong"] == 8
    assert (first["placed"], first["place"]["uvw"]) == ("auto", [1, 1, 0]) and first["moved"] < 0.5  # fitted with the CIF, without a click
    tilts = first["correction"]
    assert np.hypot(tilts["d_alpha"] - report["d_alpha"], tilts["d_beta"] - report["d_beta"]) < 0.02 and tilts["tilt_deg"] == pytest.approx(report["tilt_deg"], abs=0.02)
    agreement = measured.words("agreement")
    for shown in (f"Δα +{tilts['d_alpha']:.3f}° +{report['d_alpha']:.3f}° on the Measured page", f"Δβ sign assumed \u2212{-tilts['d_beta']:.3f}° \u2212{-report['d_beta']:.3f}° on the Measured page",
                  f"Tilt {tilts['tilt_deg']:.3f}° between the beam and the zone axis [1 1 0]", "from the bands of this structure"):
        assert shown in agreement, shown
    assert "8 of 8" in agreement and "GaAs, [1 1 0]" in agreement and "not the material" in agreement
    assert measured.js("document.querySelectorAll('#bands tbody tr').length") == 8


def test_overlay_options_change_the_picture(measured):
    seen = {"start": measured.picture("compare-pattern")}

    def step(name, action):
        action()
        seen[name] = measured.picture("compare-pattern")
    step("overlay off", lambda: measured.click("c-overlay"))
    step("overlay on again", lambda: measured.click("c-overlay"))
    assert seen["overlay on again"] == seen.pop("start") != seen["overlay off"]
    for name in ("c-edges", "c-centres", "c-labels"):
        step(name, lambda: measured.click(name))
        measured.click(name)
    measured.click("c-axes")
    assert "No other zone axis" in measured.text("compare-caption")  # the next one is 11 degrees from [110]
    measured.click("c-axes")
    step("edges at the Bragg angle", lambda: measured.choose("c-edge-kind", "bragg"))
    measured.choose("c-edge-kind", "model")
    for mode in ("fade", "swipe"):
        step(mode, lambda: measured.choose("c-mode", mode))
    measured.choose("c-mode", "off")
    for base in ("counts", "theory", "difference"):
        step(base, lambda: measured.choose("base", base))
    measured.choose("base", "contrast")
    step("full frame", lambda: measured.choose("zoom", "frame"))
    measured.choose("zoom", "area")
    assert len(set(seen.values())) == len(seen), "two options give the same picture"
    assert measured.picture("compare-pattern") == seen["overlay on again"]


def test_band_selection_by_row_by_key_and_by_click_in_the_picture(measured):
    row = "document.querySelector('#bands tbody tr[data-key=\"2 -2 0\"]')"
    measured.js(f"{row}.click()")
    assert measured.shown("profile") and "matches" in measured.text("profile-name") and measured.js("document.querySelectorAll('#profile-chart path, #profile-chart polyline').length") >= 2
    measured.js(f"{row}.focus(); {row}.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true }}))")
    assert not measured.shown("profile")
    x, y = measured.js("""(() => { const c = KV.compare.state.curves.find((v) => v.band.key === '2 -2 0').center[0], p = c.reduce((a, b) => (Math.abs(b[1] - 330) < Math.abs(a[1] - 330) ? b : a));
        const box = document.getElementById('compare-pattern').getBoundingClientRect(), beam = KV.measured.state.data.beam, k = box.width / 280;
        return [box.left + (p[0] - beam.x + 140) * k, box.top + (p[1] - beam.y + 140) * k]; })()""")
    measured.browser.click(x, y)
    assert measured.js("KV.compare.state.selected") == "2 -2 0" and measured.shown("profile")
    measured.js("KV.compare.state.selected = null; KV.compare.draw()")


def test_beta_switch_and_current_tilt_reach_every_page(measured):
    flipped = measured.compare(lambda: measured.choose("beta-sign", "-1"))
    assert flipped["correction"]["d_beta"] == pytest.approx(-measured.first["correction"]["d_beta"]) and flipped["correction"]["d_alpha"] == pytest.approx(measured.first["correction"]["d_alpha"])
    assert flipped["placed"] == "auto" and flipped["place"]["pole"] == measured.first["place"]["pole"]  # the fitted placement stays
    measured.wait("KV.measured.state.data.report.beta_sign === -1")
    assert measured.js("KV.measured.state.data.report.d_beta") == pytest.approx(flipped["correction"]["d_beta"], abs=0.02)
    assert f"Δβ sign reversed by you +{flipped['correction']['d_beta']:.3f}° +{measured.js('KV.measured.state.data.report.d_beta'):.3f}° on the Measured page" in measured.words("agreement")
    measured.compare(lambda: measured.choose("beta-sign", "1"))
    measured.browser.type_into("#alpha", "-5.18")
    result = measured.compare(lambda: measured.browser.type_into("#beta", "3.29"))
    assert measured.js("KV.compare.state.answer.zone_axes.find((z) => z.found).target_alpha") == pytest.approx(-5.18 + result["correction"]["d_alpha"], abs=1e-3)
    assert f"Target tilt α \u2212{5.18 - result['correction']['d_alpha']:.3f}°, β +{3.29 + result['correction']['d_beta']:.3f}°" in measured.words("agreement")
    measured.browser.type_into("#beta", "x")
    measured.wait("document.getElementById('compare-error').textContent !== ''")
    assert not measured.shown("agreement-card") and "Correct the tilt input" in measured.text("compare-error") and "Enter both tilts" in measured.text("tilt-error")
    measured.js("for (const id of ['alpha', 'beta']) document.getElementById(id).value = ''")
    measured.compare(lambda: measured.js("document.getElementById('beta').dispatchEvent(new Event('input'))"))


def test_wrong_placement_gives_no_correction(measured):
    """Dragging the zone axis away: the old numbers vanish at once, then the page says that nothing fits."""
    x, y = measured.js("""(() => { const c = document.getElementById('compare-pattern').getBoundingClientRect(), p = KV.compare.state.place.pole, beam = KV.measured.state.data.beam, k = c.width / 280;
        return [c.left + (p[0] - beam.x + 140) * k, c.top + (p[1] - beam.y + 140) * k]; })()""")

    def mouse(kind, dx):
        measured.browser.send("Input.dispatchMouseEvent", {"type": kind, "x": x + dx, "y": y, "button": "left", "buttons": int(kind != "mouseReleased"), "clickCount": 1})

    def drag():
        mouse("mousePressed", 0)
        for dx in (10, 25, 40):
            mouse("mouseMoved", dx)
        assert not measured.shown("agreement-card")
        mouse("mouseReleased", 40)
    wrong = measured.compare(drag)
    assert wrong["placed"] == "hand" and wrong["place"]["pole"][0] > measured.first["place"]["pole"][0] + 10 and wrong["verdict"]["result"] == "none"
    assert "not given" in measured.text("agreement") and not measured.shown("zone-card")
    assert measured.compare(lambda: measured.click("reset"))["verdict"]["result"] == "match" and measured.shown("zone-card")


def test_fit_rotation_search_and_zone_axis_test(measured):
    fitted = measured.compare(lambda: measured.click("fit"))
    assert fitted["placed"] == "fit" and fitted["moved"] < 1.0 and fitted["verdict"]["result"] == "match"
    measured.compare(lambda: measured.click("reset"))
    other = measured.compare(lambda: type_axis(measured, 1, 1, 2))
    assert other["placed"] == "search" and other["place"]["uvw"] == [1, 1, 2] and other["verdict"]["result"] != "match"
    # Tilts of a theory that is not confirmed: with a warning if it fits in part, otherwise none; never the table of the other axes.
    agreement, part = measured.words("agreement"), other["verdict"]["result"] == "partial"
    assert ("Uncertain: the theory agrees with the image only in part" in agreement) == part == measured.js("Boolean(document.querySelector('#agreement .big.uncertain'))")
    assert ("not given" in agreement) != part and not measured.shown("zone-card")
    measured.click("rank")
    measured.wait("document.querySelectorAll('#ranking tbody tr').length > 5", 120)
    assert "[1 1 0] fits best" in measured.text("ranking")
    back = measured.compare(lambda: measured.js("document.querySelector('#ranking tbody tr').click()"))
    assert back["place"]["uvw"] == [1, 1, 0] and back["verdict"]["result"] == "match"
    measured.compare(lambda: measured.click("reset"))


def test_theory_that_cannot_be_checked_gives_no_tilts(measured):
    """[3 1 2] has two strong bands in the analysed area: no verdict, so no stage moves, on the page and in the file."""
    measured.compare(lambda: measured.click("reset"))
    other = measured.compare(lambda: type_axis(measured, 3, 1, 2))
    assert other["verdict"]["result"] == "unclear" and other["verdict"]["strong"] < 3
    agreement = measured.words("agreement")
    assert "No verdict" in agreement and "not given, because too few strong bands cross the analysed area" in agreement
    assert measured.js("document.querySelector('#agreement .big')") is None and "Target tilt" not in agreement and not measured.shown("zone-card")
    rows, _ = exported(measured, "FluCam CCD -518 +329_vs_GaAs_312", picture=False)
    names = [row[0] for row in rows if row]
    assert "verdict" in names and "d alpha (deg)" not in names and "u" not in names
    assert measured.compare(lambda: type_axis(measured, 1, 1, 0))["place"]["uvw"] == [1, 1, 0]
    measured.compare(lambda: measured.click("reset"))


def test_scale_and_voltage_shape_the_calculated_pattern_only(measured):
    """The stage moves follow from the position of the zone axis and the calibration; a fitted scale follows the lattice parameter."""
    start = measured.compare(lambda: measured.click("reset"))
    volts = measured.compare(lambda: measured.browser.type_into("#p-kv", "200"))
    assert volts["place"]["kV"] == 200 and volts["correction"] == pytest.approx(start["correction"], abs=1e-12)
    assert "Voltage 200 kV, for the calculated pattern only" in measured.words("agreement")
    measured.compare(lambda: measured.click("reset"))
    measured.click("fit-scale")
    try:
        scaled = measured.compare(lambda: measured.click("fit"))
    finally:
        measured.click("fit-scale")
    beam, tilts = measured.js("[KV.measured.state.data.beam.x, KV.measured.state.data.beam.y]"), scaled["correction"]
    assert abs(scaled["place"]["scale"] - 1) > 0.002 and scaled["verdict"]["result"] == "match" and "Δα, Δβ and Tilt do not use it" in measured.words("agreement")
    assert (tilts["d_alpha"], tilts["d_beta"]) == pytest.approx(stage.correction(beam, scaled["place"]["pole"]), abs=1e-9)
    assert tilts["tilt_deg"] == pytest.approx(stage.tilt_deg(beam, scaled["place"]["pole"]), abs=1e-9)
    measured.compare(lambda: measured.click("reset"))


def test_bad_placement_input_hides_the_numbers(measured):
    measured.browser.type_into("#p-scale", "abc")
    measured.browser.pump(0.6)
    assert "scale must lie between" in measured.text("place-error") and not measured.shown("agreement-card")
    measured.compare(lambda: measured.click("reset"))
    assert measured.text("place-error") == "" and measured.shown("agreement-card")


def test_exports(measured):
    stem = "FluCam CCD -518 +329_vs_GaAs_110"
    rows, picture = exported(measured, stem)
    head = {row[0]: row[1:] for row in rows if row}
    tilts = measured.js("KV.compare.state.answer.correction")
    assert head["verdict"] == ["match"] and head["strong bands matched"] == ["8", "of", "8"]
    assert [float(head[key][0]) for key in ("d alpha (deg)", "d beta (deg)", "tilt off the zone axis (deg)")] == pytest.approx([tilts["d_alpha"], tilts["d_beta"], tilts["tilt_deg"]], abs=1e-4)
    assert "not entered" in head["image taken at alpha, beta (deg)"][0] and "target alpha, beta (deg)" not in head and "6% larger" in head["angular scale"][0]
    table = [row for row in rows if len(row) == 9 and row[0] != "h"]
    assert len(table) == measured.js("KV.compare.state.answer.bands.length") and sum(float(row[3]) >= 100 * STRONG and row[8] == "yes" for row in table) == 8
    assert ["u", "v", "w", "from beam (deg)", "d alpha (deg)", "d beta (deg)"] in rows  # the other zone axes, for a theory that agrees
    assert picture.read_bytes().startswith(b"\x89PNG") and picture.stat().st_size > 50_000


def test_exports_say_from_which_tilt_the_moves_count(measured):
    """With the tilt at which the image was taken, the moves are not those from zero: both files carry the start and the target."""
    measured.browser.type_into("#alpha", "-5.18")
    tilts = measured.compare(lambda: measured.browser.type_into("#beta", "3.29"))["correction"]
    measured.js("""window.drawn = []; window.plainFillText = window.plainFillText || CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function (text, ...rest) { window.drawn.push(text); return window.plainFillText.call(this, text, ...rest); }""")
    try:
        rows, _ = exported(measured, "FluCam CCD -518 +329_vs_GaAs_110")
        caption = " ".join(measured.js("window.drawn"))
    finally:
        measured.js("CanvasRenderingContext2D.prototype.fillText = window.plainFillText")
        measured.js("for (const id of ['alpha', 'beta']) document.getElementById(id).value = ''")
        measured.compare(lambda: measured.js("document.getElementById('beta').dispatchEvent(new Event('input'))"))
    head, target = {row[0]: row[1:] for row in rows if row}, (-5.18 + tilts["d_alpha"], 3.29 + tilts["d_beta"])
    assert [float(x) for x in head["image taken at alpha, beta (deg)"]] == [-5.18, 3.29]
    assert [float(x) for x in head["target alpha, beta (deg)"]] == pytest.approx(target, abs=1e-4)
    assert [float(head[key][0]) for key in ("d alpha (deg)", "d beta (deg)")] == pytest.approx([tilts["d_alpha"], tilts["d_beta"]], abs=1e-4)
    assert f"from α \u22125.18°, β +3.29° to α \u2212{-target[0]:.3f}°, β +{target[1]:.3f}°" in caption and "may be up to 6% larger" in caption


def test_a_crystal_that_is_not_cubic(measured):
    result = measured.compare(lambda: measured.load_cif(FIXTURES / "hexagonal_sio2.cif"))
    assert result["placed"] == "search" and result["verdict"]["result"] != "match"
    assert "not cubic" in measured.text("structure") and "approximate for" in measured.text("agreement")
    back = measured.compare(lambda: measured.load_cif(EXAMPLES / "GaAs_F-43m.cif"))
    assert back["placed"] == "auto" and back["verdict"]["result"] == "match"


def test_a_fit_is_repeated_for_another_structure(measured):
    """A placement that the user fitted must not keep its numbers for another structure: it is fitted again with that one.
    If this fit fails, the page says that the placement comes from the structure loaded before."""
    watch = """window.sent = []; window.plainFetch = window.plainFetch || window.fetch;
        window.fetch = (url, options) => { const body = String(url).endsWith('/api/compare') ? JSON.parse(options.body) : null;
          if (body) window.sent.push(body.fit);
          return body && body.fit && %s ? Promise.resolve(new Response(JSON.stringify({ error: 'The fit ran away.' }), { status: 400 })) : window.plainFetch(url, options); }"""
    assert measured.compare(lambda: measured.click("fit"))["placed"] == "fit"
    try:
        measured.js(watch % "false")
        other = measured.compare(lambda: measured.load_cif(EXAMPLES / "AlGaAs_x0.30_F-43m.cif"))
        assert other["placed"] == "fit" and other["verdict"]["result"] == "match" and measured.js("window.sent") == [["rotation"]]
        assert "from the bands of this structure" in measured.words("agreement")
        measured.js(watch % "true")  # from now on every fit fails
        kept = measured.compare(lambda: measured.load_cif(EXAMPLES / "GaAs_F-43m.cif"))
        assert kept["placed"] == "kept" and measured.js("window.sent") == [["rotation"], None] and "The fit ran away." in measured.text("compare-error")
        assert kept["place"]["pole"] == pytest.approx(other["place"]["pole"], abs=1e-9) and kept["place"]["rotation"] == pytest.approx(other["place"]["rotation"], abs=1e-9)
        assert "fitted with the structure loaded before, not with this one" in measured.words("agreement")
    finally:
        measured.js("window.fetch = window.plainFetch || window.fetch")
    assert measured.compare(lambda: measured.click("reset"))["placed"] == "measured"


def test_unusable_files_leave_no_old_numbers(measured, tmp_path):
    assert measured.load_cif(FIXTURES / "bad_number.cif") == "error"
    assert "invalid number '5.65.33'" in measured.text("cif-error") and measured.text("structure") == "" and not measured.shown("agreement-card")
    assert "choose the crystal structure" in measured.text("compare-note")
    note = tmp_path / "notes.txt"
    note.write_text("not an image")
    assert measured.measure(note) == "error"
    assert "Unsupported file type" in measured.text("upload-error") and not measured.shown("result") and measured.js("KV.measured.state.data") is None


def test_refused_image_gives_no_correction(page):
    """The HAADF detector covered the bands of this frame."""
    page.open()
    assert page.measure(frame_file("22.42.59")) == "refused"
    assert "Zone axis not found" in page.text("verdict") and "°" not in page.text("verdict") and not page.shown("nearby-card")
    page.load_cif(EXAMPLES / "GaAs_F-43m.cif")
    result = page.compare(lambda: page.click("to-compare"))
    assert result["placed"] == "start" and result["verdict"]["result"] == "none"
    assert page.shown("hand-note") and "starting point only" in page.text("agreement") and "not given" in page.text("agreement")


def drop(page, target: str, names: list[str]):
    """Drop example files on an element, as a user does with the mouse."""
    page.js(f"""(async () => {{ const data = new DataTransfer();
        for (const name of {json.dumps(names)}) data.items.add(new File([await (await fetch('examples/' + encodeURIComponent(name))).blob()], name));
        document.getElementById({json.dumps(target)}).dispatchEvent(new DragEvent('drop', {{ dataTransfer: data, bubbles: true, cancelable: true }})); }})()""", await_promise=True)


def test_image_and_cif_dropped_together(page):
    """Both files in one drop, in any order and on either box; a CIF dropped on the picture later keeps the measurement."""
    page.open()
    page.js("document.body.dataset.measured = document.body.dataset.structure = ''")
    drop(page, "cif-drop", ["GaAs_supplied.cif", "FluCam CCD -518 +329.tif"])
    page.wait("document.body.dataset.measured === 'accepted' && document.body.dataset.structure === 'loaded'", 120)
    result = page.compare(lambda: page.click("to-compare"))
    assert result["placed"] == "auto" and result["verdict"]["result"] == "match" and "Δα +2.4" in page.words("agreement")
    frame = page.js("KV.measured.state.data.frame")
    assert page.compare(lambda: drop(page, "picture", ["AlGaAs_x0.30_F-43m.cif"]))["verdict"]["result"] == "match"
    assert page.js("KV.measured.state.data.frame") == frame and "AlGaAs_x0.30_F-43m.cif" in page.words("structure") and "Δα +2.4" in page.words("agreement")


def test_no_value_for_stage_settings_that_cannot_be_read(page):
    """β reversed and a tilt that cannot be read while the image is analysed: no tilt is shown, also not in the cross-check,
    until the input is corrected. Then every β carries the chosen sign."""
    page.open()
    try:
        page.choose("beta-sign", "-1")
        page.browser.type_into("#alpha", "1")  # β is missing
        page.js("document.body.dataset.measured = ''")
        page.click("example-pattern")
        page.wait("document.body.dataset.measured === 'busy'")
        page.js("KV.app.showTab('compare')")
        assert "is being analysed" in page.text("compare-note")
        page.js("KV.app.showTab('measured')")
        page.wait("document.body.dataset.measured === 'accepted'", 120)
        page.wait("Boolean(KV.measured.state.cross)", 120)
        assert "Correct the tilt input" in page.text("verdict") and "°" not in page.text("verdict")
        assert not any(page.shown(card) for card in ("methods-card", "nearby-card", "directions-card"))
        page.browser.type_into("#beta", "0")
        page.wait("Boolean(KV.measured.state.data.report.current) && !KV.measured.state.hidden")
        report, cross, methods = page.js("KV.measured.state.data.report"), page.js("KV.measured.state.cross"), page.words("methods")
        assert report["beta_sign"] == -1 and report["current"] == [1, 0] and "sign reversed by you" in page.text("verdict")
        assert page.shown("methods-card") and methods.count("agrees") == 2
        for method in ("solver", "network"):
            assert cross[method]["d_beta"] < -1 and f"+{-cross[method]['d_beta']:.2f}° ±" in methods, method  # counted the other way
    finally:
        page.choose("beta-sign", "1")
        page.js("for (const id of ['alpha', 'beta']) document.getElementById(id).value = ''")


# --- Theory page and the window ------------------------------------------------------------------------------


def test_theory_page_without_a_measurement(page):
    page.open()
    page.js("KV.app.showTab('theory'); document.querySelector('[data-cif=\"GaAs_F-43m.cif\"]').click()")
    page.wait("document.body.dataset.theory === 'done'", 60)
    width = dict((tuple(h), w) for h, w in page.js("[...KV.theorypage.state.widths].map(([k, w]) => [k.split(' ').map(Number), w])"))
    library = bandmodel.library(server.read_crystal(page.js("KV.theory.forServer(KV.app.structure)")), VOLTAGE_V)
    assert width[2, -2, 0] == pytest.approx(bandmodel.flank_width(library.profile(library.rows.index((2, -2, 0))), SMOOTH * CAL.deg_per_px), abs=1e-6)
    first = page.js("document.querySelector('#theory-bands tbody tr').dataset.key")
    page.js("document.querySelector('#theory-bands tbody tr').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))")
    assert first in ("1 -1 1", "1 -1 -1") and page.shown("band-card")
    page.browser.type_into("#t-alpha", "99")
    assert "must lie between" in page.text("theory-error") and page.js("document.querySelectorAll('#theory-bands tbody tr').length") == 0
    page.browser.type_into("#t-alpha", "3")
    assert page.text("theory-error") == "" and page.js("KV.theorypage.state.place.pole[1]") != pytest.approx(255.5, abs=20)


@pytest.mark.parametrize("width", [1500, 1100, 760, 420])
def test_nothing_is_cut_off_in_smaller_windows(page, width):
    page.browser.viewport(width, 900)
    try:
        for tab in ("measured", "theory", "compare"):
            page.js(f"KV.app.showTab('{tab}')")
            page.browser.pump(0.2)
            assert page.js("document.documentElement.scrollWidth") <= width, tab
    finally:
        page.browser.viewport(1500, 1250)


def test_message_when_the_program_was_closed(tmp_path):
    program = server.Server()
    p = Page(program.url, tmp_path)
    try:
        p.open()
        program.stop()
        p.browser.set_files("#file", [str(EXAMPLES / "FluCam CCD -518 +329.tif")])
        p.wait("document.body.dataset.measured === 'error'", 60)
        assert "server cannot be reached" in p.text("upload-error")
    finally:
        p.browser.close()


def test_message_when_the_program_files_changed(tmp_path, monkeypatch):
    """A copy that was started before an update would serve the new page with the old code: the page says so and takes no file."""
    program = server.Server()
    p = Page(program.url, tmp_path)
    try:
        monkeypatch.setattr(server, "fingerprint", lambda: "changed after the start")
        p.browser.navigate(program.url)
        p.wait("document.body.dataset.ready === 'stale'")
        assert "program files were changed after this copy was started" in p.text("upload-error")
        p.browser.set_files("#file", [str(EXAMPLES / "FluCam CCD -518 +329.tif")])
        p.browser.pump(0.5)
        assert p.js("document.body.dataset.measured") is None and not p.browser.console_problems()
    finally:
        p.browser.close()
        program.stop()
