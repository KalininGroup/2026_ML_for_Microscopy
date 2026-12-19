"""bench.registry: concurrent loads of a slow solver all get its SOLVER (the web app lists every solver at once)."""
from concurrent.futures import ThreadPoolExecutor

from bench import registry

SLOW_SOLVER = '''
import time
time.sleep(0.5)                  # a slow import, like a solver that pulls in a large library


class Slow:
    name = "slow_s2"
    tasks = ("S2",)
    params = {}


SOLVER = Slow()
'''


def test_concurrent_loads_wait_for_the_first(solvers_dir):
    (solvers_dir / "slow_s2").mkdir()
    (solvers_dir / "slow_s2" / "solver.py").write_text(SLOW_SOLVER)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: registry.load("slow_s2"), range(8)))
    assert all(s is got[0] for s in got) and got[0].name == "slow_s2"
