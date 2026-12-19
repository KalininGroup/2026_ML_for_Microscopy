"""Smoke test: open one training sample, take a survey frame and a close-up, report timings and tube truth."""
import pathlib, time
import numpy as np
import temtwin

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = pathlib.Path(__import__('os').environ.get('TEM_CNT_DATA_DIR', ROOT / 'third_party' / 'tem_cnt_data'))

def main():
    toml = (DATA_DIR / "train/S1.toml").read_text()
    wall = time.perf_counter()
    scope, truth = temtwin.open("train-S1", samples=[toml], n=512)
    print("specimens:", scope.specimens())
    print("controls:", len(temtwin.CONTROLS), "e.g.", {k: temtwin.CONTROLS[k] for k in ("mag", "obj.focus", "exposure")})

    scope.set({"mag": 2.5e3, "obj.focus": -2e-5, "c2": 23.2})
    f = scope.acquire(0.5)
    print(f"survey: {f.data.shape}, {f.dx*1e9:.2f} nm/px, mean {f.data.mean():.1f} e/px, t={scope.t:.1f}s, wall {time.perf_counter()-wall:.1f}s")

    o = truth.obs(); c = np.array([o["obs.view_x"], o["obs.view_y"]]); h = f.dx * len(f.data) / 2
    tubes = truth.tubes(*(c - h), *(c + h))
    print(len(tubes), "tube segments in view; outer d (nm):", np.round(sorted(t["outer"] * 1e9 for t in tubes), 2)[:20])

    w2 = time.perf_counter()
    t0 = max(tubes, key=lambda t: t["outer"]) if tubes else None
    if t0:
        scope.move_to(*(np.array(t0["a"]) + t0["b"])[:2] / 2)
    scope.set({"mag": 1.2e5, "obj.focus": -8e-8, "c2": 21.2})
    g = scope.acquire(1.0)
    print(f"close-up: {g.dx*1e9:.3f} nm/px, t={scope.t:.1f}s, wall {time.perf_counter()-w2:.1f}s")
    np.savez(ROOT / "agent/smoke_frames.npz", survey=f.data, close=g.data, survey_dx=f.dx, close_dx=g.dx)

if __name__ == "__main__":
    main()
