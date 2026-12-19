from pathlib import Path
import sys, tempfile, hashlib
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "TipVoxel"))
from TipVoxel_API import Simulator

def scan(path, label):
    with Simulator(path) as sim:
        b = sim.get_bounds()
        x, y = (sum(b[k])/2 for k in "xy")
        low, high = b["z"]
        sim.reset(x, y, high)
        rows = []
        for z in np.linspace(high, low, 33)[1:]:
            result = sim.measure(x, y, float(z), 0.05)
            rows.append((z, result.frequency_shift_hz, result.current_na))
        print(label, b, sim.measurement_count, result.time_s, result)
        from datetime import datetime
        out = root / (label + "_scan_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        sim.export_history(out.with_suffix(".csv"))
        print("Output:", out)
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 4), layout="constrained")
    fig.suptitle(f"{label} | approach at ({x:g}, {y:g}) Å | 32 steps × 50 ms")
    data = np.asarray(rows)
    for i, (ax, unit, color) in enumerate(zip(fig.subplots(1, 2),
            ["Frequency shift (Hz)", "Current (nA)"], ["#126980", "#be5228"]), 1):
        ax.plot(data[:, 0], data[:, i], ".-", color=color)
        ax.set(xlabel="Commanded relative Z (Å)", ylabel=unit)
        ax.grid(alpha=.2)
    fig.savefig(out.with_suffix(".png"), dpi=150)

if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        from test_probe_dynamics import fixture
        with tempfile.TemporaryDirectory() as tmp:
            scan(fixture(Path(tmp)/"demo.h5"), "synthetic")
    else:
        path = root/"TipVoxel"/"CoPc_Current_FrequencyShift_clean.h5"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != "441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398":
                raise ValueError("CoPc SHA256 mismatch")
        scan(path, "CoPc")
