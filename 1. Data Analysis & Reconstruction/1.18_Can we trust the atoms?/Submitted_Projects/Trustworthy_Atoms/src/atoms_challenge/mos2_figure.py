"""Cross-check MoS2 localizations against published atom markers in Figure 1."""

import argparse
from base64 import b64decode
from io import BytesIO
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from matplotlib.image import imread
from scipy.ndimage import affine_transform, gaussian_filter

from .mos2_recall import run
from .smbfo_rescue import interior

XLINK = "{http://www.w3.org/1999/xlink}href"
SVG = "{http://www.w3.org/2000/svg}"
COLORS = ("rgb(76.469421%, 4.31366%, 74.900818%)",
          "rgb(100%, 97.253418%, 7.058716%)", "rgb(100%, 41.175842%, 0%)")
TARGET_NM = .015625


def numbers(value):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", value)])


def placed_center(path):
    xy = numbers(path.get("d")).reshape(-1, 2)
    a, b, c, d, x, y = numbers(path.get("transform"))
    if b or c:
        raise ValueError("Unexpected rotated figure overlay.")
    return (xy.max(axis=0) + xy.min(axis=0)) / 2 * [a, d] + [x, y]


def figure_views(svg):
    tree = ElementTree.parse(svg)
    sources = {node.get("id"): node for node in tree.iter(SVG + "image")}
    panels = []
    for node in tree.iter(SVG + "use"):
        source = sources.get(node.get(XLINK, "")[1:])
        if source is not None and source.get("width") == source.get("height") == "512":
            a, b, c, d, x, y = numbers(node.get("transform"))
            if b or c or a != d:
                raise ValueError("Unexpected figure scale.")
            panels.append((x, y, a, source))
    if len(panels) != 12:
        raise ValueError("Expected three rows of four STEM panels.")
    panels.sort(key=lambda t: (t[1], t[0]))
    marks = np.array([placed_center(node) for node in tree.iter(SVG + "path") if node.get("stroke") in COLORS])
    # The 0.2 nm scale bar in the first raw panel spans these SVG endpoints.
    ratio = TARGET_NM / (.2 * panels[0][2] / (31.019531 - 22.460938))
    for index, (raw, overlay) in enumerate(zip(panels[:4], panels[8:])):
        payload = raw[3].get(XLINK).split(",", 1)[1]
        pixels = imread(BytesIO(b64decode(payload)), format="png")[..., 0]
        xy = (marks - overlay[:2]) / overlay[2]
        in_panel = ((xy >= 0) & (xy < 512)).all(axis=1)
        material = pixels[64:448, 64:448]
        shape = (int(len(material) / ratio),) * 2
        image = affine_transform(gaussian_filter(material, ratio / 2), np.eye(2) * ratio, output_shape=shape)
        truth = interior((xy[in_panel] - 64) / ratio, shape)
        if not len(truth):
            raise ValueError("No author markers inside the scoring window.")
        yield f"figure1-{index + 1}", image, truth, TARGET_NM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(figure_views(args.svg), args.out, anchor=True)


if __name__ == "__main__":
    main()
