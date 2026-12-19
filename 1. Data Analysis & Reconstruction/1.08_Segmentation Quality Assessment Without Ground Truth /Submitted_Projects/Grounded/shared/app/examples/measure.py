# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "tifffile", "imagecodecs"]
# ///
"""The next step of your pipeline. This one measures how much of the image is lamella: uv run measure.py NAME MASK"""
import sys
import tifffile

name, mask = sys.argv[1:]
print(f"{name},{100 * (tifffile.imread(mask) == 2).mean():.2f}")
