"""Start the LaminaScope window:  python run_laminascope.py [image or stack folder] [--auto]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from laminascope.app import main  # noqa: E402

main()
