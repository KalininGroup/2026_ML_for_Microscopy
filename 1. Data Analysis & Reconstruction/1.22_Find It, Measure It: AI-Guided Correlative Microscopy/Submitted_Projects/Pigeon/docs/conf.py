import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "Pigeon"
author = "Team Pigeon"
extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
# heavy / optional deps are mocked so RTD does not need to install them
autodoc_mock_imports = ["cv2", "skimage", "sklearn", "tifffile"]
myst_heading_anchors = 3
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "reading_the_plots.md"]  # GitHub-only copy; same text lives in results.md
html_theme = "furo"
html_static_path = []
html_logo = "../pigeon.png"
html_title = "Pigeon · correlative microscopy"
myst_enable_extensions = ["colon_fence"]
html_theme_options = {
    "source_repository": "https://github.com/tipiorgup/Pigeon_project",
    "source_branch": "main",
    "source_directory": "docs/",
}
suppress_warnings = ["myst.header", "myst.xref_missing"]
