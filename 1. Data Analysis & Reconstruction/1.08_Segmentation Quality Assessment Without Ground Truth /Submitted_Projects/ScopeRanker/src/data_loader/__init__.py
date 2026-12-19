from .io import read_array, read_spacing, binarize, IMAGE_EXTENSIONS
from .roi import ROI, ROISpec, scan_folder_layout, load_manifest, validate_arrays
from .synthetic import generate_dataset, make_synthetic_roi, degrade, VARIANT_KINDS
from .zenodo import DATASETS, list_files, download_record, download_file, parse_files
from .inspect_tree import summarise_tree
from .pattern import specs_from_patterns, DEFAULT_ROI_REGEX, DEFAULT_VARIANT_REGEX
