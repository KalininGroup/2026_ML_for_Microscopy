"""Run the primary Study 14B reader with python3 . --demo."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().with_name("study14.py")), run_name="__main__")
