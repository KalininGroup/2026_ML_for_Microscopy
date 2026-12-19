import compileall, csv, json, sys, unittest, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forensics"))
from scoring import score
from paths import DATA, FEAT, TWIN, jsonl
import features, engine_v2


class Code(unittest.TestCase):
    def test_whole_tree_compiles(self):
        self.assertTrue(compileall.compile_dir(str(ROOT / "forensics"), quiet=1))


class Scoring(unittest.TestCase):
    def test_matches_organizer_scorer(self):
        spec = importlib.util.spec_from_file_location("so", DATA.parent / "score_origin.py")
        so = importlib.util.module_from_spec(spec); spec.loader.exec_module(so)
        rng = np.random.default_rng(0); L = ["sample", "instrument", "beam"]
        truth = [dict(case=f"c{i}", split="test", origin=L[rng.integers(3)], specimen=["gr", "bio", "au"][rng.integers(3)]) for i in range(60)]
        pred = {r["case"]: L[rng.integers(3)] for r in truth}
        ours = score([r["origin"] for r in truth], [pred[r["case"]] for r in truth], [r["specimen"] for r in truth])
        self.assertAlmostEqual(ours[2], so.score(pred, truth)["final"], places=1)


class Outputs(unittest.TestCase):
    def test_predictions_file(self):
        lines = (ROOT / "outputs/predictions.csv").read_text().splitlines()
        self.assertEqual(lines[0], "case,origin")
        rows = [l.split(",") for l in lines[1:]]
        cases = {c["case"] for c in csv.DictReader(open(DATA / "cases.csv")) if c["split"] == "test"}
        self.assertEqual(len(rows), 60); self.assertEqual(len({r[0] for r in rows}), 60)
        self.assertEqual({r[0] for r in rows}, cases)
        self.assertTrue(all(len(r) == 2 and r[1] in ("sample", "instrument", "beam") for r in rows))

    def test_every_row_has_a_check(self):
        for fn in ("diagnoses_test.csv", "diagnoses_dev.csv"):
            rows = list(csv.DictReader(open(ROOT / "outputs" / fn)))
            self.assertTrue(rows and all(r["suggested_check"].strip() for r in rows), fn)

    def test_frozen_predictions(self):
        frozen = (ROOT / "docs/predictions_frozen_v3.csv").read_text().split()
        self.assertEqual((ROOT / "outputs/predictions.csv").read_text().split(), frozen)


class Data(unittest.TestCase):
    def test_twin_counts_and_uniqueness(self):
        ids = [json.loads(l)["case"] for fn in ("meta_nonbio.jsonl", "meta_bio.jsonl") for l in jsonl(TWIN / fn)]
        self.assertEqual(len(ids), 1836); self.assertEqual(len(set(ids)), 1836)
        keys = [(r["case"], r["n"]) for fn in ("twin_nonbio.jsonl", "twin_bio.jsonl") for r in map(json.loads, jsonl(FEAT / fn))]
        self.assertEqual(len(keys), 7344); self.assertEqual(len(set(keys)), 7344)
        self.assertEqual(len(jsonl(FEAT / "challenge.jsonl")), 360)

    def test_shipped_features_match_recomputed(self):
        rows = {(r["case"], r["n"]): r for r in map(json.loads, jsonl(FEAT / "challenge.jsonl"))}
        c = next(c for c in csv.DictReader(open(DATA / "cases.csv")) if c["case"] == "case-026")
        d = np.load(DATA / c["file"])
        e = engine_v2.measure(d["frames"], d["stage_nm"], float(c["pixel_A"]))
        v = features.vector(e, c["specimen"], 200, float(c["dose_e_per_A2_per_s"]), float(c["counts_per_px"]))
        np.testing.assert_allclose(v, rows[("case-026", 5)]["x"], rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
