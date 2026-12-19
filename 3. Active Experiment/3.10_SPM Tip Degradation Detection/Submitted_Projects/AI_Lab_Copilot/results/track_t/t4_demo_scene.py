"""Track T: LiveTipMap on the demo scene (copilot.mcp.real.real_scene, radius 2 -> 15 nm at line 200), simulation.

    conda run -n microhack --no-capture-output python results/track_t/t4_demo_scene.py
Tip error: copilot.viewer.tip_compare.tip_error_nm (rms nm, apexes aligned, down to 14 nm = the highest spikes)."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot import contracts as c
from copilot.learned.tip_map import LiveTipMap
from copilot.mcp.real import real_scene
from copilot.viewer.tip_compare import tip_error_nm
if __name__ == "__main__":
    live = LiveTipMap()
    for seed in range(4):
        make = real_scene(seed=seed); world = make(0); tips, _ = make.truth(0)
        live.reset(world.header); t = 0.
        for y in range(world.header.n_lines):
            rec = world.step(); t0 = time.perf_counter(); m = live.step(rec)
            if m:
                t = max(t, time.perf_counter() - t0) if y > 130 else 0
                print(f"seed {seed} line {y}: radius {m.radius_nm:.0f} (truth {tips[y].radius_nm:.0f}), tip error {tip_error_nm(m, tips[y], 1., 14.):.2f} nm, nominal {tip_error_nm(c.NOMINAL_TIP, tips[y], 1., 14.):.2f}, own {m.error_nm:.2f}, depth {m.valid_depth_nm:.0f}")
        print(f"slowest call {t*1000:.0f} ms", flush=True)
