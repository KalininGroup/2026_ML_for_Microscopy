from typing import NamedTuple

from cascade_sol.data.sources import CascadeMap, load_sample


class Sample(NamedTuple):
    dataset: str
    panel: str
    site: str
    stated_strain_percent: float | None

    def load(self) -> CascadeMap:
        return load_sample(self.dataset, self.panel)


SAMPLES = {
    "Oh 2021": Sample("oh2021", "fig1c", "AA", 0.4),
    "Wong 2020": Sample("wong2020", "fig1c_low_res", "AA", 0.1),
    "Wong 2020, device B": Sample("wong2020", "fig3a", "AB", 0.2),
    "Choi 2021": Sample("choi2021natphys", "fig4a", "AB", None),
}
FINE_SCAN_OF_WONG_2020 = Sample("wong2020", "fig1c_high_res", "AA", 0.1)
