"""FACTORY-SIDE capture of illustrative frames from the EDMORE twin (public profile, development seeds only).
These are SIMULATED TEM images produced by the twin, saved for figures. usage: python capture.py MLM3_DIR PORT OUTDIR SKILLS_DIR"""
import json, sys, importlib.util, time
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
from mlm3 import skills as S
from autoscript_tem_microscope_client.enumerations import CameraType
out, skills = sys.argv[3], sys.argv[4]
m = S.connect(int(sys.argv[2]))
meta = {}
def save(name, im, note):
    a = im.data.astype(float); lo, hi = np.percentile(a, [0.5, 99.5])
    Image.fromarray((255 * np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)).astype(np.uint8)).save(f"{out}/{name}.png")
    meta[name] = dict(note=note, shape=list(a.shape), pixel_nm=im.metadata.binary_result.pixel_size.x * 1e9)
def load(task):
    sp = importlib.util.spec_from_file_location(task, f"{skills}/{task}.py"); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); return mod
try:
    seed = 2
    S.prepare(m, "tem_autofocus", seed); t0 = S.metrics(m)["defocus_nm"]
    save("autofocus_before", m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, .5), f"tem_autofocus seed {seed}, start, true defocus {t0:.1f} nm")
    load("tem_autofocus").run(m); t1 = S.metrics(m)["defocus_nm"]
    save("autofocus_after", m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, .5), f"tem_autofocus seed {seed}, after skill, true defocus {t1:.1f} nm")
    meta["autofocus"] = dict(seed=seed, start_defocus_nm=t0, end_defocus_nm=t1)
except Exception as e: meta["autofocus_error"] = repr(e)[:300]
try:
    seed = 2
    S.prepare(m, "center_c2_aperture", seed); c0 = S.metrics(m)["c2Aperture"]
    m.detectors.screen.insert(); mag = m.optics.magnification
    mag.value = min(mag.available_values, key=lambda v: abs(v.nominal - 10000)); old = m.optics.intensity
    for i in (.434, .524):
        m.optics.intensity = i
        save(f"c2_before_i{int(i*1000)}", m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, .35), f"C2 seed {seed} before centering, intensity {i}, metric {c0:.4f}")
    m.optics.intensity = old
    S.prepare(m, "center_c2_aperture", seed)
    load("center_c2_aperture").run(m); c1 = S.metrics(m)["c2Aperture"]
    m.detectors.screen.insert(); mag.value = min(mag.available_values, key=lambda v: abs(v.nominal - 10000))
    for i in (.434, .524):
        m.optics.intensity = i
        save(f"c2_after_i{int(i*1000)}", m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, .35), f"C2 seed {seed} after skill, intensity {i}, metric {c1:.4f}")
    meta["c2"] = dict(seed=seed, start_metric=c0, end_metric=c1)
except Exception as e: meta["c2_error"] = repr(e)[:300]
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
try:
    seed = 1
    params, info = S.prepare(m, "find_particles", seed)
    save("particles_field", m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.), f"find_particles seed {seed}, start field (1024 px), params {params}")
except Exception as e: meta["particles_error"] = repr(e)[:300]
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
