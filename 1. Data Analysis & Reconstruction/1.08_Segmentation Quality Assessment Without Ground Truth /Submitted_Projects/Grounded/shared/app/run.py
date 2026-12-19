# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = ["numpy", "tifffile", "imagecodecs", "mrcfile>=1.5", "pillow", "scipy", "scikit-image"]
# ///
"""Runs the app from the repository, without installing it: uv run shared/app/run.py. All options are in mask_inbox/cli.py."""
import sys
from mask_inbox.cli import main

if __name__ == "__main__":
    sys.exit(main())
