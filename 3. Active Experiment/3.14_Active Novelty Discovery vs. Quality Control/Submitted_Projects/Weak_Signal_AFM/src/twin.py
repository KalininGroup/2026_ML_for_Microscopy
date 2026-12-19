"""One small interface for every simulated microscope (or plain data set).

Every class here offers the same four things, so the sampling code never has to change:

    overview()                    cheap image of the whole area, shape (rows, cols)
    measure(row, col)             one "expensive" spectrum; every call is counted
    n_measured                    how many spectra have been taken so far
    full_spectra_for_scoring()    the hidden answer, only for computing the error at the end
"""
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


class ArrayTwin:
    """Wrap any image + spectra already in memory, for example a data set from the challenge pool."""

    def __init__(self, image, spectra, energy=None):
        self._image = np.asarray(image, dtype=float)
        self._spectra = np.asarray(spectra, dtype=float)
        if self._image.ndim != 2 or self._spectra.ndim != 3 or self._image.shape != self._spectra.shape[:2]:
            raise ValueError(f"need image (rows, cols) and spectra (rows, cols, channels), got {self._image.shape} and {self._spectra.shape}")
        self.energy = np.arange(self._spectra.shape[2]) if energy is None else np.asarray(energy)
        self.n_measured = 0

    def overview(self):
        return self._image.copy()

    def _check(self, row, col):
        rows, cols = self._image.shape
        if not (0 <= row < rows and 0 <= col < cols):
            raise IndexError(f"({row}, {col}) is outside the {rows} x {cols} image")

    def measure(self, row, col):
        self._check(row, col)
        self.n_measured += 1
        return self._spectra[row, col].copy()

    def full_spectra_for_scoring(self):
        return self._spectra


def synthetic_twin(size=40, channels=16, noise=0.02, seed=0):
    """A made-up sample: bright blobs whose spectrum depends on local brightness. For tests and dry runs."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size))
    for _ in range(6):
        r, c = rng.uniform(0, size, 2)
        image += np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * (size / 8) ** 2))
    peak = np.exp(-((np.arange(channels) - channels / 2) ** 2) / 8)
    spectra = image[..., None] ** 2 * peak + rng.normal(0, noise, (size, size, channels))
    return ArrayTwin(image + rng.normal(0, noise, image.shape), spectra)


class MexpsimuTwin(ArrayTwin):
    """The simulator of challenge 3.14 (pip install mexpsimu): recorded scanning-probe data, replayed one point at a time.

    Here `energy` holds the bias voltage of each curve point. Data sets: mexpsimu.list_presets().
    """

    def __init__(self, dataset="artificial_defect_cAFM", channel=None):
        import mexpsimu

        self.scope = mexpsimu.Microscope(dataset, default_channel=channel)
        data = self.scope.dataset
        if data.spectra is None:
            raise ValueError(f"{data.name} has no spectroscopy data")
        image = self.scope.scan_image()
        (rows, cols), (height, width) = data.measurement_shape, image.shape
        # The tip moves on the spectroscopy grid, which can be coarser than the image: take the nearest image pixel.
        nearest_rows = np.rint(np.linspace(0, height - 1, rows)).astype(int)
        nearest_cols = np.rint(np.linspace(0, width - 1, cols)).astype(int)
        super().__init__(image[np.ix_(nearest_rows, nearest_cols)], data.spectra, self.scope.excitation_waveform)

    def measure(self, row, col):
        self._check(row, col)
        self.n_measured += 1
        self.scope.move_tip_pixel(int(col), int(row))
        return self.scope.spectroscopy()[1]


class StemTwin(ArrayTwin):
    """DTMicroscope STEM twin loaded inside this Python process (no server to start)."""

    def __init__(self, data_path, image_key="Channel_000", spectra_key="Channel_001"):
        from DTMicroscope.base.stem import STEM

        self._mic, self._key = STEM(), spectra_key
        self._mic._load_dataset(str(data_path))
        self._mic._parse_dataset()
        super().__init__(
            self._mic.get_overview_image(image_key),
            self._mic.get_spectrum_image(spectra_key),
            self._mic.get_spectrum_image_e_axis(spectra_key),
        )

    def measure(self, row, col):
        self._check(row, col)
        self.n_measured += 1
        return np.asarray(self._mic.get_point_data(self._key, int(row), int(col)))


class StemServerTwin(ArrayTwin):
    """The same twin behind its Pyro5 server, controlled the way a remote microscope would be."""

    def __init__(self, data_path, uri="PYRO:microscope.server@localhost:9091", wait=240, spectra_key="Channel_001"):
        import Pyro5.api
        import Pyro5.errors

        self._key, self._mic = spectra_key, Pyro5.api.Proxy(uri)
        deadline = time.time() + wait
        while True:  # the server needs a while to start; connecting too early gives "connection refused"
            try:
                self._mic._pyroBind()
                break
            except Pyro5.errors.CommunicationError:
                if time.time() > deadline:
                    raise
                time.sleep(1)
        self._mic.initialize_microscope("STEM")
        # The server opens its file for writing and marks it as in use, so it gets a copy and the original stays intact.
        copy = Path(tempfile.mkdtemp(prefix="twin_")) / Path(data_path).name
        shutil.copyfile(data_path, copy)
        self._mic.register_data(str(copy))
        super().__init__(
            self._array(self._mic.get_overview_image()),
            self._array(self._mic.get_spectrum_image(spectrum_image_index=spectra_key)),
            self._array(self._mic.get_spectrum_image_e_axis(spectrum_image_index=spectra_key)),
        )

    @staticmethod
    def _array(reply):
        values, shape, dtype = reply
        return np.array(values, dtype=dtype).reshape(shape)

    def measure(self, row, col):
        self._check(row, col)
        self.n_measured += 1
        return self._array(self._mic.get_point_data(spectrum_image_index=self._key, x=int(row), y=int(col)))


def start_stem_server(log_path="stem_server.log"):
    """Start the DTMicroscope STEM server in the background. Call .terminate() on the result to stop it."""
    log = open(log_path, "w")
    return subprocess.Popen([sys.executable, "-m", "DTMicroscope.server.server_stem"], stdout=log, stderr=subprocess.STDOUT)
