"""Uses the real DTMicroscope server with a small made-up data file. Skipped when DTMicroscope is not installed."""
import hashlib
import socket

import numpy as np
import pytest

pytest.importorskip("DTMicroscope")
h5py = pytest.importorskip("h5py")
pyNSID = pytest.importorskip("pyNSID")
sidpy = pytest.importorskip("sidpy")

from twin import StemServerTwin, start_stem_server


def write_nsid_file(path, image, spectra, energy):
    rows, cols = image.shape
    with h5py.File(path, "w") as file:
        for i, (array, kind) in enumerate([(image, "image"), (spectra, "spectral_image")]):
            data = sidpy.Dataset.from_array(array, title=f"channel {i}")
            data.data_type = kind
            data.set_dimension(0, sidpy.Dimension(np.arange(rows), name="x", units="nm", quantity="Length", dimension_type="spatial"))
            data.set_dimension(1, sidpy.Dimension(np.arange(cols), name="y", units="nm", quantity="Length", dimension_type="spatial"))
            if array.ndim == 3:
                data.set_dimension(2, sidpy.Dimension(energy, name="energy_scale", units="eV", quantity="Energy", dimension_type="spectral"))
            pyNSID.hdf_io.write_nsid_dataset(data, file.create_group(f"Measurement_000/Channel_{i:03d}"), main_data_name=f"channel_{i}")


def test_server_returns_the_right_data_and_leaves_the_file_unchanged(tmp_path):
    with socket.socket() as probe:
        if probe.connect_ex(("localhost", 9091)) == 0:
            pytest.skip("port 9091 is already in use by another server")
    rng = np.random.default_rng(0)
    image, spectra, energy = rng.random((6, 8)), rng.random((6, 8, 12)), np.linspace(0.2, 1.1, 12)
    path = tmp_path / "small.h5"
    write_nsid_file(path, image, spectra, energy)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    for _ in range(2):  # stop and start again, as happens when the notebook is run twice
        server = start_stem_server(tmp_path / "server.log")
        try:
            twin = StemServerTwin(path)
            assert np.allclose(twin.overview(), image)
            assert np.allclose(twin.measure(4, 7), spectra[4, 7])
            assert np.allclose(twin.energy, energy)
        finally:
            server.terminate()
            server.wait(timeout=30)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == before
