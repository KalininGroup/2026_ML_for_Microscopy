"""Sample geometry: a stack of flat layers plus buried axis-aligned boxes.

Coordinates are in nm. The surface is the plane z = 0 and z grows into the
sample. Vacuum is z < 0. Boxes override the layers they sit in; a later box
overrides an earlier one where they overlap. A line that runs along y is a
box with a very long y extent.
"""
from dataclasses import dataclass, field

import numpy as np

from . import materials as mats

INF = 1e9  # nm, "infinite" extent


@dataclass
class Layer:
    material: str
    thickness: float  # nm; use np.inf for the substrate


@dataclass
class Box:
    material: str
    x: tuple  # (min, max) nm
    y: tuple
    z: tuple


@dataclass
class Sample:
    layers: list
    boxes: list = field(default_factory=list)
    name: str = "sample"

    def material_names(self):
        names = []
        for obj in list(self.layers) + list(self.boxes):
            if obj.material not in names:
                names.append(obj.material)
        return names

    def pack(self, alpha_scale=None):
        """Arrays for the numba kernel: layer tops/ids, box bounds/ids, material table."""
        names = self.material_names()
        index = {n: i for i, n in enumerate(names)}
        tops = []
        z = 0.0
        for layer in self.layers:
            tops.append(z)
            z += layer.thickness if np.isfinite(layer.thickness) else INF
        layer_top = np.array(tops, float)
        layer_mat = np.array([index[l.material] for l in self.layers], np.int64)
        if self.boxes:
            box = np.array([[*b.x, *b.y, *b.z] for b in self.boxes], float)
            box = np.clip(box, -INF, INF)
            box_mat = np.array([index[b.material] for b in self.boxes], np.int64)
        else:
            box = np.zeros((0, 6))
            box_mat = np.zeros(0, np.int64)
        table = mats.pack([mats.get(n) for n in names], alpha_scale)
        return dict(layer_top=layer_top, layer_mat=layer_mat, box=box, box_mat=box_mat,
                    materials=table, names=names)

    def material_at(self, x, y, z):
        """Material name at a point (for plotting and tests)."""
        if z < 0:
            return None
        name = None
        top = 0.0
        for layer in self.layers:
            if z >= top:
                name = layer.material
            top += layer.thickness
        for b in self.boxes:
            if b.x[0] <= x < b.x[1] and b.y[0] <= y < b.y[1] and b.z[0] <= z < b.z[1]:
                name = b.material
        return name


# ---------------------------------------------------------------- builders

def bulk(material):
    return Sample([Layer(material, np.inf)], name=f"bulk {material}")


def buried_line(depth, width=50.0, height=50.0, line="W", matrix="Si",
                cap=None, cap_thickness=0.0, x_center=0.0):
    """A line running along y, its top `depth` nm below the surface.

    Optionally a cap layer (e.g. SiO2) of `cap_thickness` nm on top of the matrix.
    `depth` is measured from the sample surface (including any cap).
    """
    layers = []
    if cap and cap_thickness > 0:
        layers.append(Layer(cap, cap_thickness))
    layers.append(Layer(matrix, np.inf))
    box = Box(line, (x_center - width / 2, x_center + width / 2), (-INF, INF),
              (depth, depth + height))
    return Sample(layers, [box],
                  name=f"{width:g} nm {line} line, {depth:g} nm under {matrix}")


def buried_grating(depth, pitch=100.0, width=50.0, height=50.0, n_lines=9,
                   line="Cu", matrix="SiO2", x_offset=0.0):
    """A grating of lines (an overlay-target-like structure) buried at `depth`."""
    centers = (np.arange(n_lines) - (n_lines - 1) / 2) * pitch + x_offset
    boxes = [Box(line, (c - width / 2, c + width / 2), (-INF, INF), (depth, depth + height))
             for c in centers]
    return Sample([Layer(matrix, np.inf)], boxes,
                  name=f"{line} grating p={pitch:g} nm, {depth:g} nm under {matrix}")


def buried_via(depth, diameter=50.0, height=100.0, via="W", matrix="SiO2"):
    """A square via (approximating a round one) for 2D maps."""
    r = diameter / 2
    box = Box(via, (-r, r), (-r, r), (depth, depth + height))
    return Sample([Layer(matrix, np.inf)], [box],
                  name=f"{diameter:g} nm {via} via, {depth:g} nm under {matrix}")
