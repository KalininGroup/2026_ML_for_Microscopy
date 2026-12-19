"""Browser integration checks. Run explicitly with python -m unittest -v viewer_smoke."""
import csv
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from app import Handler, Viewer
from quality import run


def make_case(root, with_defects=False, with_vacuum=False, bits=16):
    """Use one synthetic SEM image for both the archive and extracted input."""
    batch = root / "batch_01"
    batch.mkdir()
    mask = np.zeros((64, 96), dtype=np.uint8)
    mask[12:52, 20:76] = 2
    mask[52:56, 20:76] = 1
    image = (mask > 0).astype(np.uint16) * 60000
    if bits == 8:
        image = (mask > 0).astype(np.uint8) * 240
    shifted = np.roll(mask, 4, axis=1)
    files = {"raw": image, "A": mask, "B": shifted, "C": mask, "D": mask}
    if with_vacuum:
        files = {s: a.copy() for s, a in files.items()}
        for s in 'ABC':
            files[s][3:7, 20:28] = 4
        files['A'][12:16, 60:64] = 4
    if with_defects:
        # Two disconnected disputes share columns. A diagonal joins the lower pair.
        files["A"] = mask.copy()
        files["A"][20, 40:43] = files["A"][21, 40] = 3
        files["B"][35, 40] = files["B"][36, 41] = 3
        files["B"][0, 40] = 3
        for slot in "ABCD":
            files[slot][45, 40] = 3  # unanimous class 3 is outside the dispute
    with ZipFile(root / "data.zip", "w") as archive:
        for name, pixels in files.items():
            path = batch / f"{name}.tif"
            Image.fromarray(pixels).save(path)
            archive.write(path, path.relative_to(root))
    with (root / "data.csv").open("w", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(["image_id", "image", "label_A", "label_B", "label_C", "label_D"])
        writer.writerow(["example", *(f"batch_01/{name}.tif" for name in files)])


class ViewerBrowser(unittest.TestCase):
    bits = 16
    with_defects = False
    with_vacuum = False

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        make_case(self.root, self.with_defects, self.with_vacuum, self.bits)
        run(self.root, self.root / "scores")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.server = server
        server.viewer = Viewer(self.root, self.root / "scores")
        host = f"127.0.0.1:{server.server_port}"
        server.hosts = {host}
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        browser = playwright.chromium.launch()
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.page.set_default_timeout(10000)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.goto(f"http://{host}/")
        self.page.wait_for_selector('main[data-ready="example"]')

    def download(self, selector):
        with self.page.expect_download() as download:
            self.page.click(selector)
        with download.value.path().open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))


class EightBitSmoke(ViewerBrowser):
    bits = 8

    def test_no_depth_advice(self):
        p = self.page
        self.assertIn('8-bit', p.inner_text('#spec'))
        self.assertTrue(p.is_hidden('#depthWarning'))
        for selector in ('#figure', '#report'):
            with p.expect_download() as dl:
                p.click(selector)
            self.assertNotIn('Rankings may be less reliable', dl.value.path().read_text())
        p.click('#showMethods')
        self.assertTrue(p.is_hidden('#depthNotice'))
        self.assertEqual(self.errors, [])


class VacuumSmoke(ViewerBrowser):
    with_vacuum = True

    def test_vacuum_disputes_statistics_and_exports(self):
        p = self.page
        before = self.download('#export')
        p.click('#profileVacuum')
        self.assertIn('48 disputed pixels', p.inner_text('#profileSummary'))
        self.assertEqual(p.locator('.vacuumCard').count(), 4)
        self.assertIn('No vacuum', p.inner_text('#vacuumD'))
        self.assertIn('0.00000', p.inner_text('#vacuumB'))
        p.click('#vacuumNext')
        self.assertEqual(p.input_value('#profileColumn'), '23')
        p.click('#vacuumNext')
        p.click('#vacuumB')
        self.assertEqual(p.input_value('#goRow'), '12')
        self.assertEqual(p.input_value('#goCol'), '61')
        self.assertIn('Mask B', p.inner_text('#overlayLabel'))
        self.assertIn('A Vacuum', p.inner_text('#probe'))
        p.click('#vacuumPrev')
        self.assertEqual(p.input_value('#profileColumn'), '23')
        rows = self.download('#vacuumCSV')
        self.assertEqual([r['label'] for r in rows], list('ABCD'))
        self.assertEqual([r['vacuum_px'] for r in rows], ['48','32','32','0'])
        self.assertAlmostEqual(float(rows[0]['sd']), np.sqrt(2)/3)
        self.assertEqual(rows[3]['sd'], '')
        self.assertEqual(sum(int(r['disputed_px']) for r in self.download('#profileCSV')), 48)
        with p.expect_download() as output:
            p.click('#report')
        report = output.value.path().read_text()
        self.assertIn('Vacuum consistency', report)
        self.assertIn('No vacuum', report)
        p.click('#profileGIS')
        self.assertFalse(p.is_visible('#vacuumInspector'))
        self.assertFalse(p.is_visible('#vacuumCSV'))
        self.assertEqual(self.download('#export'), before)
        self.assertEqual(self.errors, [])

    def test_independent_vacuum_after_lock(self):
        p = self.page
        p.goto(f'http://127.0.0.1:{self.server.server_port}/independent')
        p.fill('#reviewer','vacuum')
        p.click('#begin')
        p.wait_for_selector('#cue')
        self.assertFalse(p.is_visible('#profileVacuum'))
        p.fill('#cue','Look at the visible boundary.')
        p.select_option('#confidence','Low')
        p.click('#lockObservation')
        p.click('#profileVacuum')
        p.click('#vacuumNext')
        p.click('#vacuumD')
        self.assertIn('Mask D', p.inner_text('#layer'))
        self.assertFalse(p.is_visible('#vacuumCSV'))
        self.assertFalse(p.is_visible('#results'))
        self.assertEqual(p.inner_text('#points'), '')
        self.assertEqual(self.errors, [])


class DefectRegionSmoke(ViewerBrowser):
    with_defects = True

    def test_structure_stays_separate_from_ranking(self):
        p = self.page
        before = self.download('#export')
        p.click('#structure summary')
        self.assertIn('Pixel size unavailable', p.inner_text('#structureInfo'))
        self.assertIn('Flag', p.inner_text('#structureTable'))
        rows = self.download('#structureCSV')
        self.assertEqual([r['label'] for r in rows], list('ABCD'))
        self.assertEqual(rows[1]['lam_flag'], '1')
        self.assertEqual(rows[0]['defect_um2'], '')
        self.assertGreater(int(rows[0]['samples']), 0)
        self.assertNotIn('score', rows[0])
        self.assertEqual(self.download('#export'), before)
        p.select_option('#method', 'contrast')
        self.assertEqual(self.download('#structureCSV'), rows)
        with p.expect_download() as saved:
            p.click('#report')
        report = saved.value.path().read_text()
        self.assertIn('Structural diagnostics', report)
        self.assertIn('Pixel size unavailable', report)
        self.assertNotIn('structureCSV', report)
        self.assertEqual(self.errors, [])

    def test_disjoint_regions_in_one_band(self):
        p = self.page
        ranking = self.download('#export')
        p.click('#profileDefect')
        self.assertIn('3 regions', p.inner_text('#profileSummary'))
        self.assertEqual(p.locator('#defectSelect option').count(), 3)
        self.assertIn('4 px', p.inner_text('#defectArea'))
        self.assertIn('20–21', p.inner_text('#defectBounds'))
        self.assertIn('3 px', p.inner_text('#defectWidth'))
        rows = self.download('#defectCSV')
        self.assertEqual([row['disputed_px'] for row in rows], ['4','2','1'])
        self.assertEqual([rows[0][k] for k in ('image_id','left_column','right_column','A_px','B_px')],
                         ['example','40','42','4','0'])
        self.assertEqual([row['touches_frame'] for row in rows], ['false','false','true'])
        p.click('#defectRight')
        self.assertEqual((p.input_value('#goRow'), p.input_value('#goCol')), ('20','42'))
        self.assertIn('A Crack / hole', p.inner_text('#probe'))
        p.click('#defectNext')
        self.assertIn('2 px', p.inner_text('#defectArea'))
        p.click('#defectBottom')
        self.assertEqual((p.input_value('#goRow'), p.input_value('#goCol')), ('36','41'))
        self.assertIn('B Crack / hole', p.inner_text('#probe'))
        p.click('#defectNext')
        self.assertIn('1 px', p.inner_text('#defectArea'))
        self.assertIn('frame', p.inner_text('#defectBounds'))
        self.assertEqual(p.input_value('#goRow'), '0')
        p.click('#defectNext')
        self.assertEqual(p.input_value('#defectSelect'), '0')
        p.click('#defectPrev')
        self.assertEqual(p.input_value('#defectSelect'), '2')
        p.select_option('#defectSelect','0')
        p.click('#defectTop')
        self.assertEqual(p.input_value('#goRow'), '20')
        p.click('#profileGIS')
        self.assertFalse(p.is_visible('#defectInspector'))
        self.assertEqual(self.download('#export'), ranking)
        self.assertEqual(self.errors, [])

    def test_independent_regions_only_after_observation(self):
        p = self.page
        p.goto(f'http://127.0.0.1:{self.server.server_port}/independent')
        p.fill('#reviewer', 'regions')
        p.click('#begin')
        p.wait_for_selector('#cue')
        self.assertFalse(p.is_visible('#defectInspector'))
        p.fill('#cue','Check two regions.')
        p.select_option('#confidence','Low')
        p.click('#lockObservation')
        p.click('#profileDefect')
        self.assertFalse(p.is_visible('#defectCSV'))
        p.click('#defectNext')
        p.click('#defectBottom')
        self.assertEqual(p.inner_text('#layer'), 'Mask B over SEM')
        self.assertEqual(p.input_value('#profileColumn'), '41')
        self.assertEqual(p.inner_text('#points'), '')
        self.assertFalse(p.is_visible('#results'))
        self.assertFalse(p.is_visible('#profileCSV'))
        self.assertEqual(self.errors, [])


class RankingEvidenceSmoke(ViewerBrowser):
    def test_verified_terms_and_pair_inspection(self):
        from research_ranking import make_bundle
        # Four valid vacuum masks, including three identical leaders.
        source = self.root / 'batch_01'
        for s in 'ABCD':
            path = source / f'{s}.tif'
            with Image.open(path) as im:
                mask = np.array(im)
            mask[:5] = 4
            Image.fromarray(mask).save(path)
        # Rebuild from the extracted TIFFs rather than the earlier sample archive.
        from prepare import prepare_run
        run_dir = prepare_run(self.root, self.root / 'prepared')
        bundle = self.root / 'methods'
        make_bundle(self.root, Viewer(self.root, run_dir).catalog, bundle)
        self.server.viewer = Viewer(self.root, run_dir, bundle)
        p = self.page
        p.reload()
        p.wait_for_selector('main[data-ready="example"]')
        self.assertTrue(p.is_hidden('#balance'))
        p.select_option('#method', 'chelsea_three_way')
        self.assertIn('Tied', p.inner_text('#balancePlot'))
        self.assertEqual(p.locator('#methodLeads .slotGrid').count(), 8)
        self.assertEqual(p.locator('#methodLeads [data-method="chelsea_three_way"] .shared').count(), 3)
        before = self.download('#export')
        p.select_option('#challenger', 'B')
        terms = [float(x.replace('−', '-')) for x in p.locator('.termRow b').all_text_contents()]
        scores = {r['label']: float(r['method_score']) for r in before}
        self.assertAlmostEqual(sum(terms), scores['A'] - scores['B'], delta=2e-5)
        self.assertEqual(terms[1], 0.)
        p.click('#inspectPair')
        self.assertEqual((p.input_value('#leftSlot'), p.input_value('#rightSlot')), ('B', 'A'))
        self.assertEqual(p.get_attribute('#differences', 'aria-pressed'), 'true')
        self.assertEqual(self.download('#export'), before)
        with p.expect_download() as report:
            p.click('#report')
        self.assertIn('Weighted score differences', report.value.path().read_text())
        p.click('#showMethods')
        p.click('#deepReview')
        self.assertEqual(p.input_value('#cohortBits'), '16')
        self.assertEqual(p.input_value('#baseline'), 'boundary_blend')
        self.assertEqual(p.input_value('#against'), 'chelsea_three_way')
        self.assertTrue(p.is_visible('#emptyResults'))
        p.select_option('#outcome', 'tie')
        row, = self.download('#exportComparison')
        self.assertEqual(float(row['compared_relative_gap']), 0.)
        self.assertEqual(self.errors, [])

    def test_mismatch_missing_data_and_lower_first(self):
        p = self.page
        self.assertTrue(p.is_hidden('#deepReview'))
        self.assertTrue(p.is_hidden('#balance'))
        values = p.evaluate("""() => {
          const rows = slots.map(label=>({label,peer:.5,method_score:0}));
          const vacuum = Object.fromEntries(slots.map(s=>[s,{sd:0}]));
          const valid = scoreTerms({rows},{rows},vacuum);
          const mismatch = scoreTerms({rows},{rows:rows.map(r=>({...r,method_score:.1}))},vacuum);
          const missing = scoreTerms({rows},{rows},{});
          const gap = relativeGap({rows:[{method_score:-4,tie_atol:0},{method_score:1}],gap:2});
          return [valid.A,mismatch,missing,gap];
        }""")
        self.assertEqual(values, [[0,0,0], None, None, .4])


class ViewerSmoke(ViewerBrowser):
    def test_offline_depth_comparison(self):
        from evaluation_report import build
        from experiments import freeze
        other = self.root / 'eight'
        other.mkdir()
        make_case(other, bits=8)
        with (self.root / 'data.csv').open('a') as f:
            f.write('eight,' + ','.join('eight/batch_01/'+s+'.tif' for s in ['raw',*'ABCD']) + '\n')
        from prepare import prepare_run
        run_dir = prepare_run(self.root, self.root / 'cache')
        freeze(Viewer(self.root, run_dir).catalog, self.root / 'snapshot')
        key = self.root / 'key.csv'
        key.write_text('image_id,A,B,C,D\nexample,proofread,x,y,z\neight,x,proofread,y,z\n')
        build(self.root / 'snapshot', key, self.root / 'report')
        p = self.page
        p.goto((self.root / 'report/dashboard.html').as_uri())
        self.assertEqual(p.locator('#depthScope option').count(), 1)
        self.assertEqual(p.locator('#depthPlot button').count(), 6)
        p.select_option('#depthMetric', 'ties')
        p.click('#depthPlot [data-method="score"]')
        self.assertEqual(p.input_value('#method'), 'score')
        self.assertEqual(p.input_value('#cohort'), 'all:all')
        self.assertIn('1/1 · 100.0%', p.inner_text('#depthPlot [aria-pressed=true]'))
        self.assertIn('1 8-bit and 1 16-bit', p.inner_text('#depthContext'))
        self.assertEqual(self.errors, [])

    def test_saved_ranking_and_review(self):
        page = self.page
        self.assertIn("16-bit", page.inner_text("#spec"))
        self.assertIn("Tied lead", page.inner_text("#warning"))
        self.assertIn("16-bit", page.inner_text("#depthWarning"))
        page.click("#tileB")
        self.assertIn("Mask B", page.inner_text("#overlayLabel"))
        page.click("#heat")
        self.assertEqual(page.get_attribute("#heat", "aria-pressed"), "true")
        with (self.root / "scores/ranking.csv").open(newline="") as f:
            expected = list(csv.DictReader(f))
        ranking = self.download("#export")
        self.assertEqual([r["label"] for r in ranking], [r["label"] for r in expected])
        self.assertEqual([float(r["method_score"]) for r in ranking],
                         [float(r["score"]) for r in expected])

        page.click('[data-choice="Defer"]')
        note = "Review edge, left side"
        page.fill("#note", note)
        page.click("#save")
        page.select_option("#method", "contrast")
        self.assertEqual(page.input_value("#note"), "")
        alternative = self.download("#export")
        self.assertEqual({r["method"] for r in alternative}, {"contrast"})
        self.assertEqual({r["label"]: float(r["method_score"]) for r in alternative},
                         {r["label"]: float(r["contrast"]) for r in expected})
        self.assertEqual([float(r["method_score"]) for r in alternative],
                         sorted((float(r["contrast"]) for r in expected), reverse=True))

        page.reload()
        page.wait_for_selector('main[data-ready="example"]')
        self.assertEqual(page.input_value("#note"), note)
        review, = self.download("#reviews")
        self.assertEqual((review["image_id"], review["method"], review["choice"], review["note"]),
                         ("example", "score", "Defer", note))
        self.assertEqual(review["run_id"], ranking[0]["run_id"])
        self.assertEqual(self.errors, [])

    def test_comparison_and_case_report(self):
        page = self.page
        # B is shifted four columns over 44 rows, the other three masks match.
        self.assertEqual(page.locator("#compare").count(), 1)
        page.click("#compare")
        page.select_option("#leftSlot", "A")
        page.select_option("#rightSlot", "B")
        self.assertIn("352", page.inner_text("#differenceCount"))
        def pixel(view, x, y):
            return page.locator(view).evaluate(
                "(el, pt) => [...el.getContext('2d').getImageData(...pt, 1, 1).data]",
                [x, y],
            )

        page.click("#differences")
        # The shared interior should expose the raw SEM. The displaced edge differs.
        self.assertEqual(pixel("#raw", 40, 30), [255, 255, 255, 255])
        self.assertNotEqual(pixel("#raw", 21, 30), pixel("#overlay", 21, 30))
        page.click("#edges")
        self.assertEqual(pixel("#raw", 21, 30), [255, 255, 255, 255])
        self.assertNotEqual(pixel("#raw", 20, 30), [255, 255, 255, 255])
        self.assertEqual(page.get_attribute("#edges", "aria-pressed"), "true")
        page.select_option("#leftSlot", "C")
        self.assertIn("352", page.inner_text("#differenceCount"))
        page.select_option("#rightSlot", "D")
        self.assertIn("0 pixels", page.inner_text("#differenceCount"))
        page.click("#inspect")
        page.click("#region")
        self.assertIn("25% disagreement", page.inner_text("#probe"))
        page.click("#heat")
        self.assertIn("352", page.inner_text("#voteSummary"))
        page.fill("#goRow", "15")
        page.fill("#goCol", "21")
        page.click("#locate")
        self.assertIn("25% disagreement", page.inner_text("#probe"))
        page.click("#attach")
        page.click('[data-choice="Defer"]')
        page.fill("#note", "private note")
        page.click("#save")
        page.reload()
        page.wait_for_selector('main[data-ready="example"]')
        page.click("#recall")
        self.assertIn("Row 15", page.inner_text("#probe"))
        review, = self.download("#reviews")
        self.assertEqual((review["row"], review["column"]), ("15", "21"))
        with page.expect_download() as saved:
            page.click("#report")
        report = saved.value.path().read_text(encoding="utf-8")
        self.assertNotIn("private note", report)
        self.assertIn("Rankings may be less reliable", report)
        self.assertIn(review["run_id"], report)
        self.assertIn("example", report)
        self.assertEqual(report.count("data:image/png"), 6)
        self.assertNotIn("<script", report)
        self.assertEqual(review["pixel_disagreement"], "0.25")
        self.assertIn("B Background", review["pixel_labels"])
        self.assertEqual(self.errors, [])

    def test_methods_dashboard(self):
        page = self.page
        self.assertEqual(page.locator("#method option").count(), 6)
        page.click("#showMethods")
        self.assertIn("1", page.inner_text("#cohortCount"))
        self.assertIn("1 of 1", page.inner_text("#depthNotice"))
        self.assertEqual(page.locator("#methodBars button").count(), 6)
        page.select_option("#cohortDefect", "yes")
        self.assertEqual(page.inner_text("#cohortCount"), "0")
        self.assertFalse(page.is_visible("#depthNotice"))
        page.select_option("#cohortDefect", "no")
        self.assertEqual(page.inner_text("#cohortCount"), "1")
        page.select_option("#against", "peer")
        page.select_option("#outcome", "tie")
        comparison, = self.download("#exportComparison")
        self.assertEqual(comparison["image_id"], "example")
        self.assertEqual(comparison["reference"], "score")
        self.assertEqual(comparison["compared"], "peer")
        self.assertEqual(comparison["outcome"], "tie")
        with page.expect_download() as saved:
            page.click("#exportManifest")
        info = json.loads(saved.value.path().read_text())
        self.assertEqual(comparison["experiment_id"], info["experiment_id"])
        page.click("#caseRows button")
        self.assertEqual(page.input_value("#method"), "peer")
        self.assertEqual(page.locator("#methodLeads button").count(), 6)
        page.click('#methodLeads [data-method="shape"]')
        self.assertEqual(page.input_value("#method"), "shape")
        self.assertEqual(self.errors, [])

    def test_imported_method_and_feature(self):
        from experiments import make_template
        bundle = self.root / "team"
        make_template(self.server.viewer.catalog, bundle)
        spec = bundle / "methods.json"
        config = json.loads(spec.read_text())
        config["signals"][0]["direction"] = "lower"
        spec.write_text(json.dumps(config))
        for name, values in [("scores", [1, -1, 3, 2]), ("boundary", [13, 21, 34, 55])]:
            with (bundle / (name + ".csv")).open("w", newline="") as stream:
                out = csv.writer(stream)
                out.writerow(["image_id", "label", "value"])
                for label, value in reversed(list(zip("ABCD", values))):
                    out.writerow(["example", label, value])
        self.server.viewer = Viewer(self.root, self.root / "scores", bundle)
        page = self.page
        page.reload()
        page.wait_for_selector('main[data-ready="example"]')
        page.select_option("#method", "team_score")
        self.assertNotIn("No lamella", page.inner_text("#ranks"))
        self.assertTrue(page.is_visible("#featurePanel"))
        self.assertIn("21", page.inner_text("#featureTable"))
        first = self.download("#export")[0]
        self.assertEqual(first["label"], "B")
        self.assertEqual(float(first["method_score"]), -1)
        self.assertEqual(float(first["feature_boundary"]), 21)
        page.click("#showMethods")
        page.select_option("#against", "team_score")
        row, = self.download("#exportComparison")
        self.assertEqual(row["compared_leaders"], "B")
        self.assertEqual(self.errors, [])

    def test_guided_demo_and_standalone_figure(self):
        from xml.etree import ElementTree as ET
        page = self.page
        self.assertTrue(page.is_visible('#startDemo'))
        page.click('#startDemo')
        page.wait_for_selector('#guide:not([hidden])')
        self.assertIn('example', page.inner_text('#guide'))
        page.click('[data-choice="Defer"]')
        page.fill('#note', 'private note')
        page.once('dialog', lambda dialog: dialog.dismiss())
        page.click('#guideNext')
        self.assertEqual(page.input_value('#note'), 'private note')
        page.click('#endDemo')
        self.assertTrue(page.is_hidden('#guide'))
        page.once('dialog', lambda dialog: dialog.accept())
        page.click('#startDemo')
        self.assertEqual(page.input_value('#note'), '')
        self.assertTrue(page.is_disabled('#save'))
        page.click('#endDemo')
        with page.expect_download() as dl:
            page.click('#figure')
        data = dl.value.path().read_text()
        figure = ET.fromstring(data)
        self.assertEqual(len(figure.findall('{*}image')), 2)
        self.assertIn('example', data)
        self.assertIn('16-bit', data)
        self.assertIn('Rankings may be less reliable', data)
        self.assertEqual(data.count('data:image/png;base64,'), 2)
        self.assertNotIn('private note', data)
        self.assertEqual(self.errors, [])

    def test_offline_source_matrix_is_independent_of_ranking_controls(self):
        from unittest.mock import patch
        import evaluation_report as report
        from experiments import freeze
        snap, key, out = self.root/'snap', self.root/'key.csv', self.root/'report'
        freeze(self.server.viewer.catalog, snap)
        key.write_text('image_id,A,B,C,D\nexample,x,proofread,y,z\n')
        meta = dict(cases=169, candidates=676, pixels_sha256=report.BASELINE_PIXELS)
        saved = report.source_benchmark(meta, report.BASELINE_REFERENCE)
        with patch.object(report, 'source_benchmark', return_value=saved):
            report.build(snap, key, out)
        page = self.page
        page.context.set_offline(True)
        page.goto((out/'dashboard.html').as_uri())
        self.assertEqual(page.input_value('#sourceFold'), '20')
        self.assertEqual(page.locator('#sourceStats b').all_text_contents(),
                         ['92.31%', '100.00%', '75.74%', '86.09%'])
        self.assertIn('8 of 13', page.inner_text('#cellDetail'))
        self.assertIn(saved['revision'], page.get_attribute('#selectorLink', 'href'))
        quality = page.locator('#qualityStats b').all_text_contents()
        self.assertEqual(quality, ['63.91%', '95.27%', '58.58%', '97.06%'])
        self.assertIn('13 second', page.inner_text('#rankLine'))
        first_chart = page.inner_text('#methods')
        page.locator('#sourceMatrix button').nth(3).press('Enter')
        self.assertIn('3 of 169', page.inner_text('#cellDetail'))
        page.select_option('#sourceFold', '10')
        self.assertIn('3 of 169', page.inner_text('#cellDetail'))
        self.assertEqual(page.inner_text('#methods'), first_chart)
        self.assertIn('12 second', page.inner_text('#rankLine'))
        self.assertEqual(page.locator('#qualityStats b').all_text_contents(), quality)
        page.select_option('#cohort', 'bits:16')
        self.assertEqual(page.locator('#sourceStats b').all_text_contents(),
                         ['92.31%', '99.41%', '77.51%', '86.83%'])
        self.assertEqual(page.locator('#errorBars b').all_text_contents(),
                         ['131', '0', '28', '7', '3'])
        self.assertEqual(page.locator('#sourceMatrix button').count(), 16)
        page.set_viewport_size({'width': 375, 'height': 812})
        self.assertTrue(page.locator('#classifier').evaluate('e=>e.scrollWidth<=e.clientWidth'))
        self.assertEqual(self.errors, [])

    def test_evaluation_is_offline_and_aggregate_only(self):
        import evaluation_report
        from experiments import freeze
        snap = self.root / 'snap'
        freeze(self.server.viewer.catalog, snap)
        key = self.root / 'key.csv'
        key.write_text('image_id,A,B,C,D\nexample,x,proofread,y,z\n')
        output = self.root / 'evaluation'
        evaluation_report.build(snap, key, output)
        for path in ('/source_benchmark.json', '/evaluation.html', '/key.csv', '/private/cases.csv', '/private/logo_folds.csv', '/components.csv'):
            self.assertEqual(self.page.request.get(self.page.url.rstrip('/')+path).status, 404)
        page = self.page
        page.goto((output/'dashboard.html').as_uri())
        self.assertFalse(page.is_visible('#classifier'))
        self.assertFalse(page.is_visible('#qualityPanel'))
        self.assertNotIn('00f7a662', (output/'dashboard.html').read_text())
        self.assertFalse(page.is_visible('#depthComparison'))
        self.assertFalse(page.is_visible('#logo'))
        self.assertFalse(page.is_visible('#components'))
        self.assertEqual(page.locator('#methods tbody tr').count(), 6)
        page.select_option('#metric', 'guaranteed_top2')
        page.select_option('#cohort', 'bits:16')
        page.select_option('#method', 'contrast')
        self.assertIn('16-bit', page.text_content('#chartTitle'))
        self.assertTrue(page.is_visible('#paired'))
        page.select_option('#alternative','peer')
        self.assertIn('Peer Dice', page.inner_text('#pairTitle'))
        self.assertEqual(page.locator('#matrix tbody td').count(),9)
        self.assertIn('Boundary contrast', page.inner_text('#detailTitle'))
        with page.expect_download() as dl:
            page.click('#download')
        data = dl.value.path().read_text()
        self.assertIn('<svg', data)
        self.assertIn('16-bit', data)
        self.assertNotIn('example', data)
        self.assertEqual(self.errors, [])

    def start_review(self, reviewer):
        p = self.page
        response = p.goto('http://127.0.0.1:'+str(self.server.server_port)+'/independent')
        self.assertEqual(response.status, 200)
        contrast = p.locator('#compareMode').evaluate(
            'button => getComputedStyle(button).color !== getComputedStyle(button).backgroundColor')
        self.assertTrue(contrast)
        p.fill('#reviewer', reviewer)
        p.click('#begin')
        p.wait_for_selector('#observation:visible')
        p.locator('#image').click(position={'x': 2, 'y': 2})
        self.assertEqual(p.inner_text('#points'), '(0, 0)')
        p.click('#undo')
        p.fill('#x','48')
        p.fill('#y','32')
        p.click('#mark')
        p.fill('#cue', 'Possible boundary')
        p.select_option('#confidence', 'Medium')
        p.click('#lockObservation')
        p.wait_for_selector('#candidates:visible')

    def record_review(self, choice):
        p = self.page
        p.click('#maskB')
        p.select_option('#choice', choice)
        p.click('#lockDecision')
        p.wait_for_selector('#sealed:visible')
        with p.expect_download() as download:
            p.click('#export')
        return json.loads(download.value.path().read_text())


    def test_morphology_plots_follow_source_pixels_and_keep_scores(self):
        p = self.page
        original = self.download('#export')
        self.assertEqual(p.locator('.profileTrack').count(), 4)
        p.fill('#goRow','52')
        p.fill('#goCol','21')
        p.click('#locate')
        self.assertEqual(p.input_value('#profileColumn'), '21')
        self.assertEqual(p.locator('.profileValue').all_text_contents(), ['4 px','0 px','4 px','4 px'])
        columns = self.download('#profileCSV')
        self.assertEqual(len(columns), 96)
        self.assertEqual([columns[21][k] for k in ('class_id','column','A_px','B_px','disputed_px')],
                         ['1','21','4','0','4'])
        self.assertEqual(sum(int(row['disputed_px']) for row in columns), 32)
        p.click('#profileSplit')
        self.assertIn('Coating', p.inner_text('#probe'))
        self.assertIn('25% disagreement', p.inner_text('#probe'))
        p.click('#profileDefect')
        self.assertTrue(p.is_disabled('#profileSplit'))
        self.assertIn('No candidate marks', p.inner_text('#profileSummary'))
        p.click('#profileVacuum')
        self.assertTrue(p.is_disabled('#vacuumNext'))
        self.assertTrue(p.is_disabled('#profileSplit'))
        self.assertIn('No vacuum', p.inner_text('#vacuumA'))
        self.assertFalse(p.is_visible('#defectInspector'))
        self.assertFalse(p.is_visible('#defectCSV'))
        self.assertEqual(self.download('#export'), original)
        self.assertEqual(self.errors, [])

    def test_raw_context_guides_review_before_reveal(self):
        p = self.page
        p.goto('http://127.0.0.1:'+str(self.server.server_port)+'/independent')
        p.fill('#reviewer', 'context')
        p.click('#begin')
        self.assertFalse(p.is_visible('#profiles'))
        p.select_option('#framing','partial')
        p.select_option('#damage','possible')
        p.select_option('#coating','unclear')
        p.fill('#cue','Some edges leave the field.')
        p.select_option('#confidence','Low')
        p.fill('#x','21')
        p.fill('#y','52')
        p.click('#mark')
        p.click('#lockObservation')
        p.wait_for_selector('#profiles:visible')
        self.assertFalse(p.is_visible('#profileCSV'))
        self.assertIn('visible edges', p.inner_text('#criteria'))
        self.assertIn('crack', p.inner_text('#criteria'))
        self.assertIn('A Coating', p.inner_text('#pointChecks'))
        self.assertIn('B Background', p.inner_text('#pointChecks'))
        p.click('#pointChecks button')
        self.assertEqual(p.input_value('#profileColumn'), '21')
        report = self.record_review('Defer')
        self.assertEqual(report['reviews'][0]['context'],
                         dict(framing='partial', damage='possible', coating='unclear'))
        self.assertEqual(report['reviews'][0]['points'], [[21,52]])
        self.assertFalse(p.is_visible('#results'))
        self.assertEqual(self.errors, [])

    def test_independent_request_order_and_restore(self):
        p = self.page
        requests = []
        p.on('request', lambda r: requests.append(r.url.split('/api/')[-1]) if '/api/' in r.url else None)
        self.start_review('r1')
        self.assertEqual(requests, ['independent','raw/example','overlays/example'])
        self.assertFalse(p.is_visible('#observation'))
        report = self.record_review('B')
        self.assertEqual(report['reviews'][0]['choice'], 'B')
        self.assertEqual(report['reviews'][0]['points'], [[48,32]])
        self.assertNotIn('results/example', requests)
        self.assertEqual(p.text_content('#depthWarning'), '')
        p.click('#reveal')
        p.wait_for_selector('#results tr')
        self.assertIn('16-bit', p.inner_text('#depthWarning'))
        self.assertIn('results/example', requests)
        self.assertIn('Combined score', p.inner_text('#results'))
        p.reload()
        p.fill('#reviewer','r1')
        p.click('#begin')
        p.wait_for_selector('#sealed:visible')
        self.assertFalse(p.is_visible('#choice'))
        self.assertFalse(p.is_visible('#depthWarning'))
        self.assertIn('Possible boundary', p.inner_text('#record'))
        self.assertIn('Unassessed', p.inner_text('#record'))
        self.assertEqual(self.errors, [])

    def test_compare_reviewers_and_resolve_without_rewriting_originals(self):
        self.start_review('reader1')
        a = self.record_review('A')
        self.start_review('reader2')
        b = self.record_review('B')
        p = self.page
        p.click('#compareMode')
        def upload(selector, doc):
            p.set_input_files(selector, dict(name='decisions.json',mimeType='application/json',
                                             buffer=json.dumps(doc).encode()))
        upload('#first', a)
        self.assertEqual(a['protocol'], 2)
        self.assertIn('Protocol 2', p.text_content('#run'))
        upload('#second', b)
        p.click('#compare')
        p.wait_for_selector('#resolve:visible')
        self.assertIn('0 / 1', p.inner_text('#agreement'))
        p.fill('#expert', 'reader3')
        p.select_option('#ruling', 'C')
        p.fill('#reason', 'Independent interpretation')
        p.click('#resolve')
        with p.expect_download() as dl:
            p.click('#exportPair')
        data = json.loads(dl.value.path().read_text())
        self.assertEqual(data['protocol'], a['protocol'])
        self.assertEqual(data['reviewers'], [a,b])
        self.assertEqual(data['decisions'][0]['choice'], 'C')
        p.click('#compare')
        p.wait_for_selector('#resolved:visible', timeout=1500)
        self.assertIn('reader3', p.inner_text('#resolved'))
        for changed in [a, dict(b,experiment='wrong'), dict(b,reviews=b['reviews']*2),
                        dict(b,reviews=[dict(b['reviews'][0],context=None)]),
                        dict(b,reviews=[dict(b['reviews'][0],points=[[96,32]])])]:
            upload('#second',changed)
            p.click('#compare')
            p.wait_for_selector('#error:visible')
            self.assertFalse(p.is_visible('#resolve'))
        self.assertEqual(self.errors, [])


    def test_protocol_mismatch_cannot_contribute_to_agreement(self):
        self.start_review('current')
        doc = self.record_review('A')
        p = self.page
        p.click('#compareMode')
        def upload(field, review):
            p.set_input_files(field, dict(name='review.json', mimeType='application/json',
                                          buffer=json.dumps(review).encode()))
        upload('#first', doc)
        old = dict(doc, reviewer='other')
        old.pop('protocol', None)
        for incompatible in (old, dict(old, protocol=1), dict(old, protocol=3)):
            upload('#second', incompatible)
            p.click('#compare')
            p.wait_for_selector('#error:visible', timeout=2000)
            self.assertIn('protocol', p.inner_text('#error').lower())
            self.assertFalse(p.is_visible('#agreement'))
            self.assertFalse(p.is_visible('#exportPair'))
        other = dict(doc, reviewer='other')
        upload('#second', other)
        p.click('#compare')
        p.wait_for_selector('#agreement:visible')
        self.assertIn('1 / 1', p.inner_text('#agreement'))
        upload('#first', old)
        p.click('#compare')
        p.wait_for_selector('#error:visible')
        self.assertFalse(p.is_visible('#agreement'))
        self.assertFalse(p.is_visible('#exportPair'))
        self.assertEqual(self.errors, [])

    def test_deferred_cases_excluded_and_no_raw_rankings(self):
        self.start_review('r1')
        first = self.record_review('Defer')
        self.start_review('r2')
        second = self.record_review('B')
        p = self.page
        root = 'http://127.0.0.1:'+str(self.server.server_port)
        self.assertEqual(set(p.request.get(root+'/api/independent').json()),
                         {'ids','experiment','run','inputs','protocol'})
        self.assertEqual(set(p.request.get(root+'/api/raw/example').json()), {'bits','image'})
        self.assertEqual(set(p.request.get(root+'/api/masks/example').json()), set('ABCD'))
        p.click('#compareMode')
        for field, doc in [('first',first),('second',second)]:
            p.set_input_files('#'+field, dict(name='r.json',mimeType='application/json',
                                             buffer=json.dumps(doc).encode()))
        p.click('#compare')
        p.wait_for_selector('#agreement:visible')
        self.assertIn('Unavailable',p.inner_text('#agreement'))
        self.assertIn('1 deferred',p.inner_text('#agreement'))
        self.assertEqual(self.errors, [])
