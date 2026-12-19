# thin clients for the DTMicroscope digital twins (Pyro5 servers)
# AFM server on 9092, STEM server on 9091
import os, sys, time, socket, subprocess
import numpy as np
import Pyro5.api

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DT = os.path.join(ROOT, "vendor", "DTMicroscope")
AFM_DATA = os.path.join(DT, "DTMicroscope", "test", "datasets", "dset_spm1.h5")
STEM_DATA = os.path.join(DT, "data", "STEM", "SI", "test_stem.h5")


def wait_port(port, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            socket.create_connection(("localhost", port), 1).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def start_server(kind):
    # the package's run_server_* commands use nohup, which doesn't exist on windows,
    # so just launch the server script directly
    port = 9092 if kind == "afm" else 9091
    if wait_port(port, 0.5):
        return None
    script = os.path.join(DT, "DTMicroscope", "server", f"server_{kind}.py")
    # server output goes to a file, otherwise the server holds the caller's stdout open
    # and anything like `script | tail` never finishes
    log = open(os.path.join(ROOT, f"server_{kind}.log"), "w")
    p = subprocess.Popen([sys.executable, script], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL)
    if not wait_port(port):
        raise RuntimeError(f"{kind} server didn't come up on {port}")
    return p


def arr(res):
    a, shape, dtype = res
    return np.array(a, dtype=dtype).reshape(shape)


class AFM:
    def __init__(self, data=AFM_DATA, start=True):
        if start:
            start_server("afm")
        self.m = Pyro5.api.Proxy("PYRO:microscope.server@localhost:9092")
        self.m.initialize_microscope("AFM", data_path=data)
        self.m.setup_microscope(data_source="Compound_Dataset_1")
        info = dict(self.m.get_dataset_info())
        self.channels = info["signals"][:len(info["scans"])]
        self.extent = (self.m.x_min, self.m.x_max, self.m.y_min, self.m.y_max)

    def scan(self, channels=("HeightRetrace",), I=None, dz=5e-9, trace="forward", direction="horizontal",
             tip_radius=None):
        # the twin only applies the first effect in the list, so PID and tip don't stack
        mod = []
        if I is not None:
            mod.append({"effect": "real_PID", "kwargs": {"I": float(I), "dz": float(dz), "sample_rate": 2000}})
        if tip_radius is not None:
            mod.append({"effect": "real_tip", "kwargs": {"r_tip": float(tip_radius)}})
        return arr(self.m.get_scan(channels=list(channels), modification=mod or None,
                                   direction=direction, trace=trace))

    def line(self, coord, direction="horizontal", channels=("HeightRetrace",), I=None, dz=5e-9, trace="forward"):
        mod = None
        if I is not None:
            mod = [{"effect": "real_PID", "kwargs": {"I": float(I), "dz": float(dz), "sample_rate": 2000}}]
        return arr(self.m.scan_individual_line(direction=direction, coord=float(coord), channels=list(channels),
                                               modification=mod, trace=trace))

    def path(self, points, channels=("HeightRetrace",)):
        return arr(self.m.scan_arbitrary_path(path_points=np.asarray(points).tolist(), channels=list(channels)))

    def go_to(self, x, y):
        self.m.go_to(float(x), float(y))
        return self.m.x, self.m.y

    def spectrum(self):
        s, y = self.m.get_spectrum()
        return arr(s), arr(y)


class STEM:
    def __init__(self, data=STEM_DATA, start=True):
        if start:
            start_server("stem")
        self.m = Pyro5.api.Proxy("PYRO:microscope.server@localhost:9091")
        self.m.initialize_microscope("STEM")
        self.m.register_data(data)
        self.image = arr(self.m.get_overview_image())
        self.energy = arr(self.m.get_spectrum_image_e_axis())

    def spectrum(self, i, j, key="Channel_001"):
        # i, j are pixel indices into the overview image
        return arr(self.m.get_point_data(key, int(i), int(j)))

    def full_cube(self, key="Channel_001"):
        # ground truth, for scoring only. a real run wouldn't have this
        return arr(self.m.get_spectrum_image(key))
