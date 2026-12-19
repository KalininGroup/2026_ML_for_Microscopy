"""Prepare the four external microscopy pretraining sources offline."""

import hashlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

SEED = 0
# The only globals the MoS2 pickle needs (checked with pickletools before loading).
ALLOWED_PICKLE_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
}
# Simulation ranges, measured on known pixels of our 19 STEM images:
# first autocorrelation peak at 14 to 18 px, white noise share of the residual variance 0.1 to 0.8.
N_SIMULATED = 300
SIMULATED_SIZE = 256
LATTICE_CONSTANT_RANGE_PX = (13.0, 18.0)
TWIST_ANGLE_RANGE_DEG = (1.0, 12.0)
BILAYER_PROBABILITY = 0.4
CONTAMINATION_PROBABILITY = 0.5
VACANCY_FRACTION_RANGE = (0.0, 0.05)
ELECTRON_DOSE_RANGE = (1.0, 30.0)

# Warwick filter, set by eye on 2000 random crops: below a lattice score of 100 most crops show noise, blobs or edges.
WARWICK_HIGHPASS_SIGMA = 6.0
WARWICK_PEAK_RADIUS = (5, 40)  # spatial frequencies in cycles per 96 px, i.e. periods of 2.4 to 19 px
WARWICK_MIN_PEAK_ANGLE_DEG = 25.0
WARWICK_MIN_LATTICE_SCORE = 100.0
# Consecutive crops are partly sorted by source; within this log10 difference of median and std they count as one.
WARWICK_SAME_SOURCE_LOG_DIFFERENCE = 0.05


def level_spm(image: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Subtract a least-squares plane and then the median of every row, both from known pixels only.

    Args:
        image: height map, rows are scan lines, shape (height, width).
        known: True where the pixel is measured, shape (height, width).

    Returns:
        Levelled image, shape (height, width); unknown pixels keep their (levelled) values.
    """
    row_index, column_index = np.indices(image.shape)
    design = np.stack([np.ones(known.sum()), row_index[known], column_index[known]], axis=1)
    coefficients, _, _, _ = np.linalg.lstsq(design, image[known], rcond=None)
    levelled = image - (coefficients[0] + coefficients[1] * row_index + coefficients[2] * column_index)
    row_medians = np.array([np.median(levelled[row, :][known[row, :]]) if known[row, :].any() else 0.0
                            for row in range(image.shape[0])])
    return levelled - row_medians[:, None]


def normalise_robust(image: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Subtract the median and divide by the interquartile range of the known pixels.

    Args:
        image: image, shape (height, width).
        known: True where the pixel is measured, shape (height, width).

    Returns:
        Normalised float32 image, shape (height, width).
    """
    quartile_low, median, quartile_high = np.percentile(image[known], [25, 50, 75])
    spread = quartile_high - quartile_low
    if spread <= 0:
        spread = np.std(image[known])
    if not np.isfinite(spread) or spread <= 0:
        raise ValueError("Invalid spread for external image")
    return ((image - median) / spread).astype(np.float32)



def prepare_mos2(raw: Path, output: Path) -> None:
    """Read a trusted MoS2 pickle with a restricted unpickler and save it levelled."""
    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            if (module, name) not in ALLOWED_PICKLE_GLOBALS:
                raise pickle.UnpicklingError(f"blocked {module}.{name}")
            return super().find_class(module.replace("numpy.core", "numpy._core"), name)

    with (raw / "MoS2_analysis_processed_data.pkl").open("rb") as stream:
        entries = RestrictedUnpickler(stream).load()
    images = np.stack([
        normalise_robust(level_spm(entry["image"], np.ones((224, 224), bool)), np.ones((224, 224), bool))
        for entry in entries])
    print(f"mos2: {images.shape[0]} images of {images.shape[1]}x{images.shape[2]} px, "
          f"{len({entry['sampleLabel'] for entry in entries})} samples, values rescaled per image to 0..255 by the authors")
    np.savez_compressed(
        output, images=images,
        sample_ids=np.array([entry["sampleLabel"] for entry in entries]),
        source=np.array("Moses and Reinhart, Penn State, https://zenodo.org/records/8432222"),
        license=np.array("CC BY 4.0"))


def prepare_basno3(raw: Path, output: Path) -> None:
    """Read the BaSnO3 AFM archive, read the unique HeightRetrace channels and save them levelled."""
    from igor2 import binarywave

    with zipfile.ZipFile(raw / "AFM.zip") as archive:
        images, sample_ids, seen_hashes = [], [], set()
        for member in sorted(archive.namelist()):
            if not member.lower().endswith(".ibw") or member.startswith("__MACOSX"):
                continue
            wave = binarywave.load(io.BytesIO(archive.read(member)))["wave"]
            channel_names = [label.decode() for label in wave["labels"][2]] if len(wave["labels"]) > 2 else []
            if "HeightRetrace" not in channel_names:
                print(f"  basno3: skipped {member} (no HeightRetrace channel, likely a cropped detail view)")
                continue
            # Igor stores [x, y, channel]; transpose so rows are scan lines. labels[2][0] is an empty header.
            height_nm = wave["wData"][:, :, channel_names.index("HeightRetrace") - 1].T.astype(np.float64) * 1e9
            content_hash = hashlib.sha256(height_nm.tobytes()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            known = np.ones(height_nm.shape, bool)
            images.append(normalise_robust(level_spm(height_nm, known), known))
            file_name = member.split("/")[-1]
            sample_ids.append(file_name.split("_")[0] + "_" + file_name.split("_")[1])
    print(f"basno3: {len(images)} unique scans of {images[0].shape} px from {len(set(sample_ids))} samples")
    np.savez_compressed(
        output, images=np.stack(images), sample_ids=np.array(sample_ids),
        source=np.array("Parker et al., Cornell University, https://zenodo.org/records/23348710"),
        license=np.array("CC BY 4.0"))


def simulate_graphene(random_generator: np.random.Generator) -> np.ndarray:
    """Simulate one HAADF-STEM image of graphene or twisted bilayer graphene.

    Atoms are Gaussian spots on a honeycomb lattice with random rotation, scale, shear, vacancies,
    an optional smooth contamination layer and Poisson plus Gaussian noise.

    Args:
        random_generator: NumPy random generator.

    Returns:
        Simulated image, shape (SIMULATED_SIZE, SIMULATED_SIZE).
    """
    size = SIMULATED_SIZE
    lattice_constant = random_generator.uniform(*LATTICE_CONSTANT_RANGE_PX)
    first_angle = random_generator.uniform(0, np.pi / 3)
    layer_angles = [first_angle]
    if random_generator.random() < BILAYER_PROBABILITY:
        layer_angles.append(first_angle + np.deg2rad(random_generator.uniform(*TWIST_ANGLE_RANGE_DEG)))
    distortion = np.eye(2) + random_generator.normal(0, 0.02, (2, 2))
    atom_density = np.zeros((size, size))
    cell_count = int(size / lattice_constant * 1.6) + 2
    cell_i, cell_j = np.meshgrid(np.arange(-cell_count, cell_count), np.arange(-cell_count, cell_count))
    for angle in layer_angles:
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        basis_a = lattice_constant * rotation @ np.array([1.0, 0.0])
        basis_b = lattice_constant * rotation @ np.array([0.5, np.sqrt(3) / 2])
        for sublattice_offset in [0.0, 1.0 / 3.0]:
            positions = (np.outer(cell_i.ravel() + sublattice_offset, basis_a)
                         + np.outer(cell_j.ravel() + sublattice_offset, basis_b)) @ distortion.T + size / 2
            positions = positions + random_generator.normal(0, 0.03 * lattice_constant, positions.shape)
            inside = np.all((positions >= 0) & (positions < size - 1), axis=1)
            vacancy_fraction = random_generator.uniform(*VACANCY_FRACTION_RANGE)
            kept = positions[inside & (random_generator.random(len(positions)) > vacancy_fraction), :]
            # Bilinear splatting keeps sub-pixel positions before the Gaussian blur.
            row_floor, column_floor = np.floor(kept[:, 0]).astype(int), np.floor(kept[:, 1]).astype(int)
            row_fraction, column_fraction = kept[:, 0] - row_floor, kept[:, 1] - column_floor
            for row_step, column_step, weight in [(0, 0, (1 - row_fraction) * (1 - column_fraction)),
                                                  (1, 0, row_fraction * (1 - column_fraction)),
                                                  (0, 1, (1 - row_fraction) * column_fraction),
                                                  (1, 1, row_fraction * column_fraction)]:
                np.add.at(atom_density, (row_floor + row_step, column_floor + column_step), weight)
    spot_sigma = random_generator.uniform(0.15, 0.25) * lattice_constant
    image = ndimage.gaussian_filter(atom_density, spot_sigma) * 2 * np.pi * spot_sigma ** 2
    if random_generator.random() < CONTAMINATION_PROBABILITY:
        smooth_field = ndimage.gaussian_filter(random_generator.normal(size=(size, size)),
                                               random_generator.uniform(15, 40))
        smooth_field = (smooth_field - smooth_field.mean()) / smooth_field.std()
        coverage = 1 / (1 + np.exp(-3 * (smooth_field - random_generator.uniform(-1, 1.5))))
        image = image * (1 - 0.7 * coverage) + coverage * random_generator.uniform(1, 4) * image.mean()
    dose = random_generator.uniform(*ELECTRON_DOSE_RANGE)
    counts = random_generator.poisson(np.clip(image, 0, None) * dose).astype(np.float64)
    return counts + random_generator.normal(0, 0.5 * np.sqrt(dose), counts.shape)


def prepare_simulated_graphene(raw: Path, output: Path) -> None:
    """Simulate N_SIMULATED graphene images and save them normalised."""
    random_generator = np.random.default_rng(SEED)
    known = np.ones((SIMULATED_SIZE, SIMULATED_SIZE), bool)
    images = np.stack([normalise_robust(simulate_graphene(random_generator), known) for _ in range(N_SIMULATED)])
    print(f"simulated_graphene: {images.shape[0]} images of {images.shape[1]}x{images.shape[2]} px")
    np.savez_compressed(
        output, images=images,
        sample_ids=np.array([f"simulated_{index:04d}" for index in range(N_SIMULATED)]),
        source=np.array(f"own simulation, prepare_data.py, SEED={SEED}"), license=np.array("own work"))


def prepare_warwick(raw: Path, output: Path) -> None:
    """Load the Warwick 96x96 STEM crops, keep dark-field crops with a visible 2D lattice and save them.

    The file is a plain float32 array (checked header, loaded without pickle). Filter per crop:
    1. empty: constant crops and exact repeats are dropped.
    2. lattice: on the high-passed crop (minus a Gaussian blur, sigma WARWICK_HIGHPASS_SIGMA) the power spectrum
       needs a second peak at least WARWICK_MIN_PEAK_ANGLE_DEG away from the direction of the strongest one, above
       WARWICK_MIN_LATTICE_SCORE times the median power of the frequency ring. Noise, edges, blobs and stripes fail.
    3. dark field: atoms bright on a dark background give a positive skewness of the high-passed crop.
    """
    path = raw / "96x96_stem_crops.npy"
    crops = np.load(path, mmap_mode="r", allow_pickle=False)
    window = np.outer(np.hanning(96), np.hanning(96))
    frequency_row, frequency_column = np.meshgrid(np.fft.fftfreq(96) * 96, np.fft.fftfreq(96) * 96, indexing="ij")
    radius = np.hypot(frequency_row, frequency_column)
    direction = np.degrees(np.arctan2(frequency_row, frequency_column)) % 180
    ring = (radius >= WARWICK_PEAK_RADIUS[0]) & (radius <= WARWICK_PEAK_RADIUS[1])
    seen_hashes, verdicts, log_intensity = set(), [], np.zeros((len(crops), 2))
    for index in range(len(crops)):
        crop = np.asarray(crops[index, :, :, 0], dtype=np.float64)
        log_intensity[index, :] = np.log10(np.median(crop) + 1), np.log10(crop.std() + 1)
        content_hash = hashlib.sha256(crop.tobytes()).hexdigest()
        if crop.std() == 0 or content_hash in seen_hashes:
            verdicts.append("empty or repeat")
            continue
        seen_hashes.add(content_hash)
        standardised = (crop - crop.mean()) / crop.std()
        highpass = standardised - ndimage.gaussian_filter(standardised, WARWICK_HIGHPASS_SIGMA, mode="reflect")
        power = np.abs(np.fft.fft2(highpass * window)) ** 2
        strongest = np.argmax(np.where(ring, power, 0.0))
        angle_difference = np.abs(direction - direction.flat[strongest])
        angle_difference = np.minimum(angle_difference, 180 - angle_difference)
        lattice_score = np.where(ring & (angle_difference >= WARWICK_MIN_PEAK_ANGLE_DEG), power, 0.0).max() / np.median(power[ring])
        if lattice_score < WARWICK_MIN_LATTICE_SCORE:
            verdicts.append("no lattice")
        elif stats.skew(highpass[8:88, 8:88].ravel()) <= 0:
            verdicts.append("bright field")
        else:
            verdicts.append("kept")
    verdicts = np.array(verdicts)
    # Estimated source: a new one starts wherever median or std jumps between consecutive crops.
    jump = np.abs(np.diff(log_intensity, axis=0)).max(axis=1) > WARWICK_SAME_SOURCE_LOG_DIFFERENCE
    source_number = np.concatenate([[0], np.cumsum(jump)])
    kept = np.flatnonzero(verdicts == "kept")
    print(f"warwick: {len(crops)} crops; " + ", ".join(f"{name} {int((verdicts == name).sum())}" for name in
          ["empty or repeat", "no lattice", "bright field", "kept"]) +
          f"; estimated sources: {source_number[-1] + 1} in all, {len(np.unique(source_number[kept]))} among the kept")
    images = []
    for index in kept:
        crop = np.asarray(crops[index, :, :, 0], dtype=np.float64)
        images.append(normalise_robust(crop, np.ones(crop.shape, bool)))
    np.savez_compressed(
        output, images=np.stack(images),
        sample_ids=np.array([f"estimated source {number}" for number in source_number[kept]]),
        source=np.array("Ede, University of Warwick, https://doi.org/10.5281/zenodo.3689490 (96x96_stem_crops.npy)"),
        license=np.array("CC BY 4.0"))
