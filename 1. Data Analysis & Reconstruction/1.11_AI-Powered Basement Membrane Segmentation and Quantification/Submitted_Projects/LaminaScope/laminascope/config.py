"""All tunable thresholds in one place. Lengths are in nanometres unless the name says otherwise.

These are proposed defaults, not validated clinical cut-offs. Every value is written into the
exported findings file so a result can always be traced back to the settings that produced it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class Params:
    # --- tracing -------------------------------------------------------------------------
    min_object_nm2: float = 4000.0      # detected/painted blobs smaller than this are ignored
    prune_spur_factor: float = 2.5      # side branches shorter than factor x local band width are noise
    prune_spur_min_nm: float = 120.0
    min_trace_nm: float = 250.0         # traces shorter than this are not measured
    path_step_nm: float = 0.0           # 0 = automatic (pixel size, clamped to 4..16 nm)
    path_smooth_nm: float = 45.0        # smoothing of the centre line

    # --- ribbon / thickness --------------------------------------------------------------
    ribbon_half_width_nm: float = 0.0   # 0 = automatic from the band width (250..600 nm)
    smooth_along_nm: float = 35.0       # averaging along the membrane before reading profiles
    smooth_across_nm: float = 3.5
    noise_reference: float = 10.0       # grey-level noise above which the averaging is lengthened (up to 3x)
    appearance: str = "auto"            # "auto", "between_lines" (grey band between membranes) or "dark_band"
    feature_scale_nm: float = 16.0      # half-distance used for the line / edge detectors
    inner_guard_nm: float = 12.0        # edges closer than this to the centre line are not taken as boundaries
    search_nm: float = 320.0            # how far out from the centre line a boundary is looked for
    search_decay_nm: float = 120.0      # of several edges the nearer one is preferred, with this fall-off
    dark_band_scale_nm: float = 50.0    # single dark band: distance at which band and surroundings are compared
    boundary_z: float = 2.8             # boundary must be this many robust sigmas above background
    boundary_z_low: float = 1.2         # ...but a clear boundary may be followed while it stays above this
    min_boundary_run_nm: float = 130.0  # a boundary seen over less than this is taken for noise
    min_thickness_nm: float = 15.0
    max_thickness_nm: float = 900.0
    rara_max_px_nm: float = 5.6         # lamina rara / densa are only attempted at this pixel size or finer
    rara_contrast: float = 0.12         # densa core must be darker than the lucent shoulders by this share of the band-to-membrane contrast
    rara_smooth_along_nm: float = 80.0
    rara_run_nm: float = 80.0           # the layered profile must persist this long along the membrane
    densa_min_nm: float = 10.0
    rara_max_nm: float = 70.0           # a lucent layer wider than this means the membrane belongs to something else

    # --- continuity / gaps ---------------------------------------------------------------
    min_gap_nm: float = 60.0            # unresolved stretches shorter than this are ignored
    max_bridge_nm: float = 1500.0       # two trace ends further apart than this are not treated as one membrane
    bridge_angle_deg: float = 50.0
    bridge_intact_fraction: float = 0.6 # a bridge showing a band over this fraction is a detector miss, not a gap
    edge_margin_nm: float = 80.0        # trace ends this close to the image border are not gaps

    # --- thickening / thinning -----------------------------------------------------------
    thick_ratio: float = 1.5
    thin_ratio: float = 0.6
    thick_mad_k: float = 3.0
    thickness_run_nm: float = 150.0     # deviation must persist this long along the membrane
    reference_thickness_nm: float = 0.0 # 0 = use the median of the image / stack itself

    # --- branching / infolding -----------------------------------------------------------
    tortuosity_window_nm: float = 600.0
    tortuosity_thr: float = 1.25
    turn_window_nm: float = 300.0
    turn_thr_deg: float = 100.0
    infold_run_nm: float = 100.0

    # --- deposits ------------------------------------------------------------------------
    deposit_z: float = 4.5              # raised from 3.0: the real-image flags at 3.3-3.9 showed no clear mass
    deposit_min_nm: float = 30.0        # minimum extent both along and across the band
    deposit_inside_min: float = 0.5     # share of the mass that must lie between the two boundaries

    # --- layers --------------------------------------------------------------------------
    layer_search_nm: float = 450.0      # how far either side to look for parallel bands
    layer_flag_count: int = 3           # two is normal where epithelial and endothelial laminae are unfused
    layer_run_nm: float = 200.0
    redup_z: float = 3.5
    redup_run_nm: float = 200.0

    # --- 3D (SBF-SEM) --------------------------------------------------------------------
    z_spacing_nm: float = 70.0          # README says ~70 nm; the file metadata says 50 nm
    max_slice_shift_nm: float = 160.0   # how far the membrane may move between neighbouring slices

    # --- experimental parts: not shown to work on real tissue ------------------------------
    split_layers: bool = False          # report lamina rara and lamina densa separately (fine images only)
    experimental_flags: bool = True     # deposit, multilamination, reduplication and lamellation rules (shown with *)
    lamellation_max_nm: float = 3000.0  # strands must rejoin within this length to count as lamellation
    show_tilt_correction: bool = False  # tilt and tilt-corrected thickness in stacks

    # --- pattern discovery ---------------------------------------------------------------
    window_nm: float = 300.0
    max_clusters: int = 6
    outlier_fraction: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


ORGANS = ["lung (alveolus)", "kidney (glomerulus)", "other"]      # the box also accepts any typed name
