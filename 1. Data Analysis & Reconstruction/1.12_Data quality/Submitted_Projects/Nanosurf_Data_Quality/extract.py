"""Extract forward/backward channels of the Nanosurf .nhf silicon scans into one compact file.
Usage: python extract.py <folder with .nhf files> data/silicon.npz"""
import sys, glob, os, json
import h5py, numpy as np

CHANNELS = {"Topography": "topo", "Z-Controller In": "err"}
META = ["item_name", "scan_direction", "scan_line_rate", "wavemode_amplitude_value", "wavemode_excitation_amplitude_value",
        "z_ctrl_setpoint_value", "spm_probe_calibration_spring_constant", "spm_probe_calibration_q_factor",
        "spm_probe_calibration_resonance_frequency", "spm_probe_nominal_tip_radius", "spm_probe_model_name"]

def txt(v):
    return v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") and np.size(v) == 1 else str(v))

def read_nhf(path):
    out, meta = {}, {"name": os.path.basename(path)[:-4]}
    with h5py.File(path, "r") as h:
        meta["created"] = txt(h.attrs["created"])
        g = h["group_0000"]
        meta["size_nm"] = float(g.attrs["rect_axis_range"][0]) * 1e9
        meta.update({k: txt(g.attrs[k]) for k in META if k in g.attrs})
        for q in g.values():
            if not isinstance(q, h5py.Group):
                continue
            seg = txt(q.attrs["segment_name"])[:3].lower()                 # 'for' / 'bac'
            nx, ny = [int(v) for v in q.attrs["rect_axis_size"]]
            for d in q.values():
                name = txt(d.attrs.get("signal_name", ""))
                if name in CHANNELS and d.size == nx * ny:
                    z = d[()].astype(float).reshape(ny, nx)
                    if name == "Topography": z *= 1e9                      # nm
                    out[f"{CHANNELS[name]}_{seg}"] = z.astype(np.float32)
    return out, meta

if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.nhf")), key=lambda p: (os.path.basename(p).split("_")[0], int(p.split("_")[-1][:-4])))
    stack, metas = {}, []
    for f in files:
        o, m = read_nhf(f); metas.append(m)
        for k, v in o.items(): stack.setdefault(k, []).append(v)
    os.makedirs(os.path.dirname(sys.argv[2]) or ".", exist_ok=True)
    np.savez_compressed(sys.argv[2], meta=json.dumps(metas), **{k: np.stack(v) for k, v in stack.items()})
    print(len(files), "scans", {k: np.stack(v).shape for k, v in stack.items()})
