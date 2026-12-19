import numpy as np, Pyro5.api
mic = Pyro5.api.Proxy("PYRO:microscope.server@localhost:9092")
mic.initialize_microscope("AFM", data_path=r"USER\PycharmG\HackathonNSF_ext\DTMicroscope\DTMicroscope\test\datasets\dset_spm1.h5")
mic.setup_microscope(data_source="Compound_Dataset_1")
mic.get_dataset_info()   # Height, Amplitude1/2, Phase1/2, Frequency; 5x5 um, 256x256


a, shape, dt = mic.get_scan(channels=["HeightRetrace"])
img = np.array(a, dtype=dt).reshape(shape)[0]
