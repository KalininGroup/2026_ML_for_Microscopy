import json
import tempfile
import unittest
from pathlib import Path

from budget_sweep import config, MODES, SIZES, summarize


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = []
        for n in SIZES:
            for mode in MODES:
                folder = Path(tmp.name) / f"{n}-{mode}"
                folder.mkdir()
                args = config(n,mode)
                d = dict(config=vars(args), samples=8*n**3, dwell_total_s=args.budget)
                for name in ("df_Hz","near_df_Hz","current_nA","force_pN","energy_meV","forward_Hz"):
                    d[name] = {"rmse": 1.}
                (folder/"metrics.json").write_text(json.dumps(d))
                self.paths.append(folder)

    def test_exact_pairing(self):
        rows = summarize(reversed(self.paths))
        self.assertEqual([r["samples"] for r in rows], [8*n**3 for n in SIZES for _ in MODES])
        for bad in (self.paths[1:], self.paths + self.paths[:1]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_reject_inconsistent_data(self):
        file = self.paths[0]/"metrics.json"
        original = file.read_text()
        for key,value in (("samples",1), ("dwell_total_s",0), ("energy_meV",{"rmse":-1})):
            file.write_text(json.dumps({**json.loads(original),key:value}))
            with self.assertRaises(ValueError):
                summarize(self.paths)
        d = json.loads(original)
        d["config"]["eval_xy"] = 11
        file.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            summarize(self.paths)
