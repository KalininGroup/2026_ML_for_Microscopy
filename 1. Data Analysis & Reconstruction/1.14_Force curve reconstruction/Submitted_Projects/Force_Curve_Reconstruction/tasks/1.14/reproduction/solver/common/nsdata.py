"""Loader for the real WaveMode NMA example file shipped inside the nanosurf PyPI package."""
import pathlib, numpy as np, nanosurf
from nanosurf.utils.io import nhf_reader

NHF = pathlib.Path(nanosurf.__file__).parent / "apps/wavemode_nma_analysis/example_data/SBS-PS_example_data.nhf"

def load(segment_name="Forward"):
    f = nhf_reader.NHFFileReader(verbose=False)
    assert f.read(NHF), "cannot read nhf"
    m = f.measurement[f.measurement_name(0)]
    seg = m.segment[segment_name]
    nx, ny = m.dataset_size_x, m.dataset_size_y
    sens = float(m.attribute["spm_probe_calibration_deflection_sensitivity"])
    k = float(m.attribute["spm_probe_calibration_spring_constant"])
    defl = seg.read_channel("NMA Deflection"); inter = seg.read_channel("NMA Interaction")
    d = np.array(defl.dataset, dtype="f8"); F = np.array(inter.dataset, dtype="f8")
    assert defl.unit == "V" and inter.unit == "V", (defl.unit, inter.unit)
    d = d * sens * 1e9            # nm  (same conversion as vendor wavemode_nma_analysis.py)
    F = F * sens * k * 1e9        # nN
    n = d.size // (nx * ny)
    topo = np.array(seg.read_channel("Topography").dataset, dtype="f8").reshape(ny, nx)
    return dict(dist_nm=d.reshape(nx * ny, n), force_nN=F.reshape(nx * ny, n), topo_m=topo, nx=nx, ny=ny, n=n,
                size_m=m.dataset_range_x)

if __name__ == "__main__":
    D = load()
    print("curves", D["dist_nm"].shape, "topo", D["topo_m"].shape, "scan size m", D["size_m"])
    F = D["force_nN"]; d = D["dist_nm"]
    print("force nN min/max", F.min().round(2), F.max().round(2), "| dist nm min/max", d.min().round(1), d.max().round(1))
    print("mean curve force (every 10th sample):", np.round(F.mean(0)[::10], 2))
    print("mean curve dist  (every 10th sample):", np.round(d.mean(0)[::10], 1))
    print("argmax force idx: median", int(np.median(F.argmax(1))), "argmin force idx: median", int(np.median(F.argmin(1))))
    print("topo range nm", (np.ptp(D["topo_m"]) * 1e9).round(1))
