"""Registered fields, crop coordinates and microscope charges. No test labels."""

import hashlib
from collections import Counter

from .files import DATA, check, checked, read_json, rows

QUICK, LONG, SE = "bse_low", "bse_high", "se_low"
SIZE = 1024
PIXELS = SIZE**2
PANEL_SIZES = {"centre": 1, "interior": 16, "edge": 16, "shift1": 8, "shift2": 8}
TAG_VIEW = {"quick": QUICK, "small": QUICK, "se": SE, "long": LONG}


def pixel_hash(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def data_file(relative):
    manifest = read_json(DATA / "checksums.json")
    return checked(DATA / relative, manifest[relative])


def scan_id(region, view=QUICK):
    return int(region["views"][view]["file_id"])


def prices(region):
    """One unit equals one microsecond per pixel on a 1024 × 1024 field."""
    return {v: round(region["views"][v]["dwell_s"] * 1e6, 8) for v in (QUICK, LONG, SE)}


def fields():
    index = read_json(data_file("fields.json"))
    models = read_json(data_file("models.json"))
    regions = index["regions"]
    check(not index["synthetic"] and len(regions) == 12, "Expected 12 HCCI regions")
    check(len({scan_id(r) for r in regions}) == 12, "Duplicate scan")
    check(len({r["specimen"] for r in regions}) == 3, "Expected three held-out folds")
    for held in {r["specimen"] for r in regions}:
        donors = [r["roi"] for r in regions if r["specimen"] != held]
        check(
            len(donors) == 8 and donors == models["donors"][held],
            f"Wrong donors for {held}",
        )
    return regions


def locations(region):
    """Preserve the exact integer origins used in the two different shift checks."""
    scan = scan_id(region)
    sites = []
    height, width = region["original_hw"]
    for row in rows(data_file("locations.csv")):
        if int(row["scan"]) != scan:
            continue
        for key in ("scan", "window", "x", "y"):
            row[key] = int(row[key])
        x, y = row["x"], row["y"]
        check(0 <= x <= width - SIZE and 0 <= y <= height - SIZE, "Crop outside image")
        if row["panel"] == "centre":
            check([y, x, SIZE, SIZE] == region["crop_yxhw"], "Incorrect centre")
        sites.append(row)
    check(
        Counter(p["panel"] for p in sites) == PANEL_SIZES, f"Incomplete grid for {scan}"
    )
    check(len({(p["x"], p["y"]) for p in sites}) == len(sites), "Repeated crop")
    check(len({site_key(p) for p in sites}) == len(sites), "Repeated identifier")
    return sites


def site_key(site):
    return f"{site['panel']}_{site['window']}"


def crop(array, site):
    y, x = site["y"], site["x"]
    return array[y : y + SIZE, x : x + SIZE]
