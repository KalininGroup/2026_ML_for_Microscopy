"""Configuration per sample: registration bridges, classes, example request, and costs."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class ChannelConfig(BaseModel):
    name: str
    file: str  # path relative to the data folder
    px_um: tuple[float, float]  # (dy, dx)
    unit: str
    px_source: str  # metadata file and field from which px_um came
    energy: str | None = None  # .npy file of energies, only for the EDS cube
    sidecar: str | None = None
    # Metadata of another base name, relative to the data folder; without it, the .json next to it


class FeaturesConfig(BaseModel):
    pits: list[str]  # channels where the step looks for pits
    scratches: str  # height channel of the scratches
    class_name: str  # material class whose regions go into the catalog
    kind: Literal["region", "domain", "filament"]


class SampleStateConfig(BaseModel):
    grid: str  # channel whose grid receives the sample state; its frame comes from frames
    probe_height: tuple[str, str | None]  # height measured by the probe (AFM or FIRE): (trace, retrace or None)
    bsd_height: bool  # outside the probe, the height reported by the BSD geometry
    mechanics: dict[str, str]  # property → channel; only in polymer
    check: str | None  # channel whose own phases are compared to the state by Dice


class ContrastConfig(BaseModel):
    grid: str  # channel whose grid receives the contrast; its frame comes from frames
    height: str  # AFM channel that provides the relief
    responses: list[str]  # channels whose contrast is decomposed


class SampleConfig(BaseModel):
    sample: Literal["brass", "polymer", "wire"]
    channels: list[ChannelConfig]
    bridges: list[tuple[str, str, str, str | None]]  # (fixed, moving, physical, confirming channel or None)
    classes: list[str]
    example_request: str
    costs_s: dict[str, float]  # seconds per measured unit: eds_pixel, afm_line, fire_line
    tip_radius_um: float | None  # nominal tip radius, the afm_tip_radius from the metadata; None: no metadata
    features: FeaturesConfig
    frames: list[list[str]]
    # One per acquisition: channels from the same scan, with the same shape and same pixel
    state: SampleStateConfig
    contrast: ContrastConfig

    def frame(self, grid: str) -> list[str]:
        """The grid and the other channels of its acquisition, in declared order; only the grid if it is not in frames.
        With two bridges to the same channel, the one that comes first wins (`registration.bridge_to_frame`)."""
        acquisition = next((q for q in self.frames if grid in q), [])
        return [grid, *(c for c in acquisition if c != grid)]


def load_config(sample: str) -> SampleConfig:
    """Load the sample configuration from the samples directory."""
    path = Path(__file__).parent / "samples" / f"{sample}.json"
    return SampleConfig.model_validate_json(path.read_text(encoding="utf-8"))
