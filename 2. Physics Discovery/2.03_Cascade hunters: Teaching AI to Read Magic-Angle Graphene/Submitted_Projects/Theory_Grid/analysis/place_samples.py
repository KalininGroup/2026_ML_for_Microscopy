from itertools import combinations

import numpy as np
from placement import (
    Calibration,
    Placement,
    calibrate,
    infer_eps,
    lower_splittings,
    median_law,
    place,
)
from placement_figure import draw_figure
from readings import measure, print_features, read_features, summarize
from run_qmc import (
    CASCADES,
    COLDER,
    FITTED_TO_SAMPLES,
    OTHER_BANDS,
    REFERENCE,
    RELAXED_SCAN,
    SCANNED_STRAINS_PERCENT,
    SPLITTING_SCAN,
    STRAIN_SCAN,
    load_result,
    result_file,
)
from samples import FINE_SCAN_OF_WONG_2020, SAMPLES
from whole_maps import (
    Similarities,
    branch_images,
    compare,
    least_similar_twist_angles,
    similarity,
)

from cascade_sol.config import MaterialConfig
from cascade_sol.data.branches import splitting_mev
from cascade_sol.data.labels import CASCADE_NAMES
from cascade_sol.data.sources import CascadeMap, load_ipt, load_ordered_qmc, load_qmc

REFERENCE_IN_DATASET = "11.6 K, 0.15 % strain"
MATERIALS_WITH_SAME_EPS = [
    MaterialConfig(strain_percent=0.4),
    *OTHER_BANDS,
    COLDER,
    MaterialConfig(strain_percent=0.4, is_relaxed=True),
    REFERENCE,
]


def main() -> None:
    samples = {name: sample.load() for name, sample in SAMPLES.items()}
    theories = load_theories()
    sample_features = {name: read_features([source]) for name, source in samples.items()}
    theory_features = {name: read_features(maps) for name, maps in theories.items()}
    print_features(sample_features)
    print_features(theory_features)

    calibrations = calibrate(SPLITTING_SCAN)
    placements = {name: place(source, calibrations) for name, source in samples.items()}
    fine_scan = place(FINE_SCAN_OF_WONG_2020.load(), calibrations)
    print_placements(placements | {"Wong 2020, fine scan": fine_scan})
    print_eps_from_other_calculations(samples, calibrations)
    print_tests_with_known_eps(calibrations)

    similarities = compare_whole_maps(samples)
    scan_features = [theory_features[result_file(material).stem] for material in STRAIN_SCAN]
    law = median_law(calibrations)
    draw_figure(sample_features, scan_features, placements, similarities, law)


def load_theories() -> dict[str, list[CascadeMap]]:
    computed = {
        result_file(material).stem: [load_result(material)] for material in (*CASCADES, REFERENCE)
    }
    return computed | {
        "QMC of the dataset": [load_qmc("11.6 K")],
        "QMC of the dataset, 0.15 % strain, relaxed": [load_qmc(REFERENCE_IN_DATASET)],
        "QMC of the dataset, 46.4 K": [load_qmc("46.4 K")],
        "QMC of the dataset, ordered state": [load_ordered_qmc()],
        "86 IPT cascades": [load_ipt(name) for name in CASCADE_NAMES],
    }


def print_placements(placements: dict[str, Placement]) -> None:
    for name, placement in placements.items():
        print(f"{name}: strain {placement.strain_percent} %")
        print(f"    eps {placement.eps} with strain")
        print(f"    eps {placement.eps_without_strain} without strain")
        print(f"    eps {placement.eps_from_ipt} from IPT")


def print_eps_from_other_calculations(
    samples: dict[str, CascadeMap], calibrations: list[Calibration]
) -> None:
    here, dataset = load_result(REFERENCE), load_qmc(REFERENCE_IN_DATASET)
    excess_mev = measure(splitting_mev, [here]).median - measure(splitting_mev, [dataset]).median
    other_calibrations = {
        "a relaxed lattice": calibrate(RELAXED_SCAN),
        f"splittings {excess_mev:.1f} meV smaller": lower_splittings(calibrations, excess_mev),
    }
    for name, source in samples.items():
        for assumption, calibrations_with_it in other_calibrations.items():
            print(f"{name}: eps {place(source, calibrations_with_it).eps} with {assumption}")


def print_tests_with_known_eps(calibrations: list[Calibration]) -> None:
    scatter = summarize([calibration.scatter_mev for calibration in calibrations])
    print(f"the computed splittings scatter around their law by {scatter} meV")
    law = median_law(calibrations)
    for material in MATERIALS_WITH_SAME_EPS:
        name = result_file(material).stem
        print_test(name, load_result(material), material.strain_percent, law)
    dataset = load_qmc(REFERENCE_IN_DATASET)
    print_test("QMC of the dataset", dataset, REFERENCE.strain_percent, law)


def print_test(name: str, source: CascadeMap, strain_percent: float, law: np.ndarray) -> None:
    splitting = measure(splitting_mev, [source]).median
    eps = infer_eps(splitting, strain_percent, law)
    print(f"{name}: splitting {splitting:.1f} meV, read as eps {eps:.1f}")


def compare_whole_maps(samples: dict[str, CascadeMap]) -> dict[str, Similarities]:
    sample_images = {name: branch_images(source) for name, source in samples.items()}
    scan_images = [branch_images(load_result(material)) for material in STRAIN_SCAN]
    ipt_images = [branch_images(load_ipt(name)) for name in CASCADE_NAMES]
    similarities = {
        name: compare(images, scan_images, ipt_images) for name, images in sample_images.items()
    }
    for name, (to_strain_scan, to_best_ipt) in similarities.items():
        print(f"{name}: correlation with the best of the IPT maps {to_best_ipt}")
        for strain_percent, found in zip(SCANNED_STRAINS_PERCENT, to_strain_scan, strict=True):
            print(f"    with QMC at {strain_percent} % strain {found}")
    for name, material in FITTED_TO_SAMPLES.items():
        found = similarity(sample_images[name], branch_images(load_result(material)))
        print(f"{name} and the cascade fitted to it: correlation {found}")
    for (one, images), (other, other_images) in combinations(sample_images.items(), 2):
        print(f"{one} and {other}: correlation {similarity(images, other_images)}")
    least = least_similar_twist_angles(ipt_images)
    print(f"two IPT maps that differ only in theta: correlation at least {least}")
    for material, variant in (STRAIN_SCAN[0], "11.6 K"), (REFERENCE, REFERENCE_IN_DATASET):
        found = similarity(branch_images(load_result(material)), branch_images(load_qmc(variant)))
        print(f"{result_file(material).stem} and the dataset: correlation {found}")
    return similarities


if __name__ == "__main__":
    main()
