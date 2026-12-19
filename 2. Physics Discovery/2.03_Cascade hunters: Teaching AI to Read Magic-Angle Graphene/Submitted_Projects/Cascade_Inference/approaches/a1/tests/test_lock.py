"""Locked tuning specifications and decision tie breaks, no tuning population."""
import json
from pathlib import Path
import unittest

from approaches.a1 import method as m
from approaches.a1.tests.test_method import fixture, spec
from notes.a1.audit import decide


class Lock(unittest.TestCase):
    def test_selection(self):
        def row(rate, exact=10, free=2, seconds=1, safe=True):
            return dict(metrics=dict(overall=rate), exact=exact, free=free,
                        seconds=seconds, screen=dict(passed=safe))

        rows = dict(official=row(.5), nominal=row(.6), equal=row(.6),
                    risky=row(.95, safe=False), few=row(.7, free=1),
                    exact=row(.7, exact=11), slower=row(.7, seconds=2), b=row(.7), a=row(.7))
        self.assertEqual(decide(rows), ["exact", "few", "a", "b", "slower"])
        rows["official"] = row(.7)
        self.assertEqual(decide(rows), [])

    def test_locked_pairs(self):
        lock = json.loads(Path("notes/a1/lock.json").read_text())
        lib = m.Library(False)
        a, b = fixture(lib, 3), fixture(lib, 73)
        for alias, source in lock["aliases"].items():
            self.assertEqual(spec(alias)["params"], spec(source)["params"])
        for key in lock["order"][1:]:
            name = key.split("/")[-1]
            with self.subTest(name=name):
                cfg = spec(name)
                predict = m.build(cfg["params"], cfg["seed"], {})
                ab = predict(a), predict(b)
                self.assertEqual(ab[::-1], (predict(b), predict(a)))
                self.assertTrue(all(m.triple(p) in lib.triples for p in ab))
