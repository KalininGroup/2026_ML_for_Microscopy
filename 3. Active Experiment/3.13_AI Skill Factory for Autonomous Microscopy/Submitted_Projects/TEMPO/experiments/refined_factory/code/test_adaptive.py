import unittest,sqlite3,tempfile
from pathlib import Path
from planner_check import validate,check
from claude_model import reserve,RESERVE,TOTAL
class TestAdaptive(unittest.TestCase):
    def test_disallowed(self):
        for body in ['import sys','return xs.append(1)','return choose(xs,ys)','return open("x")','while True: pass','return xs.__class__','def nested(): pass']:
            with self.assertRaises(ValueError):validate('def choose(xs, ys):\n    '+body)
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):check('def choose(xs, ys): return (0,False)')
    def test_reserve(self):
        db=sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        reserve(db,RESERVE)
        with self.assertRaises(SystemExit):reserve(db,RESERVE)
        db.execute('UPDATE calls SET cost=?',(TOTAL,))
        db.commit()
        with self.assertRaises(SystemExit):reserve(db,TOTAL*2)
    def test_candidate(self):
        path=Path('experiments/adaptive-01/attempt-4/proposal.txt')
        if path.exists():
            _,stats=check(path.read_text())
            self.assertEqual(stats['failed'],0)
            self.assertEqual(stats['frames'],15)
