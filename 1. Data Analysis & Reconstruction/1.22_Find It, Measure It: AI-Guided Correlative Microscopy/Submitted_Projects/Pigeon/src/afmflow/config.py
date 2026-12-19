"""Per-field configuration. Paths are relative to the dataset root folder.

Each field names its channels by ROLE; missing roles switch the corresponding steps off:
  afm_trace / afm_retrace : AFM topography (retrace optional -> noise from adjacent rows)
  ref                     : image that defines the reference grid (SEM secondary electrons)
  height_ref              : a second height map to compare AFM against (BSD height, or a coarser AFM scan)
  registration            : 'package_json' (brass feature-anchored transform) or 'stage' (saved scan coordinates)
  material                : channels whose contrast means 'material change' (BSD composition, EDS, FIRE, AFM phase)
  quadrants               : four BSD quadrant images (enables the BSD surface-geometry step)
"""
BRASS = "FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass"
POLY = "FusionScope_Hackathon_Polymer_Dataset_20261202/FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer"
WIRE = "FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths/Wire_Dataset/data/Superconducting_Wire/AFM_SEM_EDS"

DEFAULTS = dict(
    level_order=1, level_clip=2.5,              # robust plane fit
    crop_top_px="auto",                         # scan-start settling rows; int or 'auto'
    smooth_px=2, std_win_px=15, ent_radius_px=7,
    thresh_z=2.5, min_region_px=None, min_region_um2=0.35,   # AFM feature detection
    compare_res_um=0.15,                        # common resolution for AFM-vs-reference comparison
    relief_z=6.0,                               # relief flag: p95-p5 relief > relief_z * noise
    r_min_um=0.5, min_comp_px=None, min_comp_um2=0.12, merge_um=1.0, max_comp_per_channel=25,
    tile_px=64, ent_bin_sigma=1.0, tile_detrend=True, min_valid=0.9,
    refine_ecc=False,                           # use OpenCV ECC-refined registration as the final one
    apply_found_offset=False,                   # move the AFM by the offset found by the registration check
    factors=(0.8, 1.0, 1.2),                    # threshold perturbations for the stability score
    hp_um=3.0,                                  # BSD-geometry high-pass
    lm_n=12, lm_patch_um=1.0, lm_search_um=3.0, lm_min_ncc=0.4, lm_exclude_um=3.0,
)

FIELDS = {
    "brass": dict(
        sample="Cu-Zn brass", base=BRASS,
        afm_trace="SEM_BSD_AFM/afm_height_trace_acquired.tif",
        afm_retrace="SEM_BSD_AFM/afm_height_retrace_acquired.tif",
        ref="SEM_BSD_AFM/sem_secondary_electron.tif",
        height_ref=dict(path="SEM_BSD_AFM/height_shape_from_shading_processed.tif", label="BSD shape-from-shading height", to_um=True),
        registration=dict(method="package_json", path="SEM_BSD_AFM/afm_height_trace_acquired_feature_aligned_to_sem.json"),
        material=[
            dict(name="BSD composition", path="SEM_BSD_AFM/composition_processed.tif", bg_um=5.0, z_thr=5.0, detect=True),
            dict(name="EDS Zn fraction", fraction=("EDS/eds_Zn_map_on_sem_grid.npy", "EDS/eds_Cu_map_on_sem_grid.npy"),
                 grid="ref", smooth_px=5, bg_um=None, z_thr=2.5, detect=False),
        ],
        quadrants=dict(NE="SEM_BSD_AFM/bsd_NE.tif", NW="SEM_BSD_AFM/bsd_NW.tif", SE="SEM_BSD_AFM/bsd_SE.tif", SW="SEM_BSD_AFM/bsd_SW.tif"),
        params=dict(crop_top_px=40, min_region_px=150, min_comp_px=150),   # verified brass settings
        notes=["registration: package feature-anchored transform (single landmark: the inclusion)"],
    ),
    "polymer_fine": dict(
        sample="PS/LDPE polymer, fine area", base=POLY + "/fine_area",
        afm_trace="SEM_BSD_AFM/afm_topography_trace.tif", afm_retrace="SEM_BSD_AFM/afm_topography_retrace.tif",
        ref="SEM_BSD_AFM/sem_se_7p5kV.tif",
        height_ref=dict(path="SEM_BSD_AFM/bsd_height_shape_from_shading.tif", label="BSD shape-from-shading height", to_um=True),
        registration=dict(method="stage"),
        material=[
            dict(name="BSD composition", path="SEM_BSD_AFM/bsd_composition.tif", bg_um=5.0, z_thr=5.0, detect=True),
            dict(name="FIRE stiffness", path="SEM_BSD_AFM/fire_stiffness_trace.tif", bg_um=5.0, z_thr=5.0, detect=True, same_scan_as_afm=True),
            dict(name="FIRE adhesion", path="SEM_BSD_AFM/fire_adhesion_trace.tif", bg_um=5.0, z_thr=5.0, detect=False, same_scan_as_afm=True),
        ],
        params=dict(apply_found_offset=False),
        notes=["saved stage coordinates only (no curated registration); registration offset is diagnostic only and never automatically applied"],
        quadrants=dict(NE="SEM_BSD_AFM/bsd_ne.tif", NW="SEM_BSD_AFM/bsd_nw.tif", SE="SEM_BSD_AFM/bsd_se.tif", SW="SEM_BSD_AFM/bsd_sw.tif"),
    ),
    "polymer_broad": dict(
        sample="PS/LDPE polymer, broad area", base=POLY + "/broad_area",
        afm_trace="SEM_BSD_AFM/afm_topography_trace.tif", afm_retrace="SEM_BSD_AFM/afm_topography_retrace.tif",
        ref="SEM_BSD_AFM/sem_se_broad.tif",
        height_ref=dict(path="SEM_BSD_AFM/bsd_height_broad.tif", label="BSD height", to_um=True),
        registration=dict(method="stage"),
        material=[
            dict(name="BSD composition", path="SEM_BSD_AFM/bsd_composition_broad.tif", bg_um=5.0, z_thr=5.0, detect=True),
            dict(name="FIRE stiffness", path="SEM_BSD_AFM/fire_stiffness_trace.tif", bg_um=5.0, z_thr=5.0, detect=True, same_scan_as_afm=True),
            dict(name="FIRE adhesion", path="SEM_BSD_AFM/fire_adhesion_trace.tif", bg_um=5.0, z_thr=5.0, detect=False, same_scan_as_afm=True),
        ],
        quadrants=dict(NE="SEM_BSD_AFM/bsd_ne_broad.tif", NW="SEM_BSD_AFM/bsd_nw_broad.tif", SE="SEM_BSD_AFM/bsd_se_broad.tif", SW="SEM_BSD_AFM/bsd_sw_broad.tif"),
    ),
    "wire_afm": dict(
        sample="Nb3Sn wire, correlated AFM field inside the 60 um SE/EDS field", base=WIRE,
        afm_trace="afm_topography_retrace_60um_500px.tif",
        afm_retrace="afm_topography_retrace_20um_500px.tif", retrace_label="repeat scan (file labelled 20 um)",
        ref="se_60um_4000px.tif", ref_block=4,
        height_ref=None,
        # the saved scan size/position of this AFM file fail an independent check, so the AFM is placed by
        # matching its height to the EDS Nb phase map (scale searched around 1/3 of the metadata size)
        registration=dict(method="match", target="EDS Nb", scales=[round(0.28 + 0.01 * i, 2) for i in range(13)], hp_um=5.0,
                          check_exclude_prefix="EDS"),   # EDS placed the AFM, so only SE can check it independently
        material=[dict(name=f"EDS {e}", path=f"eds_{e}_60um_1000px.tif", bg_um=5.0, z_thr=5.0, detect=True) for e in ("Cu", "Nb", "Sn", "Ta")],
        params=dict(noise_hp_px=3, min_comp_um2=0.5),
        notes=["AFM file labelled 60 um matches the EDS Nb/Sn/Cu maps only at ~1/3 scale (NCC ~0.67): it is a ~20 um scan; "
               "its metadata scan size and position are not used, the AFM is placed by EDS matching",
               "file labelled 20 um is a repeat scan of the same field (pixel correlation 0.98), used here as the repeat scan for noise",
               "the 60 um SE image matches the AFM at no tested scale/flip/rotation (best NCC <= 0.09); SE-to-EDS alignment is unverified"],
    ),
    "wire_700um_survey": dict(
        sample="Nb3Sn wire, 700 um SE/EDS overview (no AFM)", base=WIRE,
        afm_trace=None, ref="se_700um_1000px.tif", height_ref=None, registration=dict(method="stage"),
        material=[dict(name=f"EDS {e}", path=f"eds_{e}_700um_1000px.tif", bg_um=50.0, z_thr=5.0, detect=True)
                  for e in ("Cu", "Nb", "Sn", "Al", "Si", "O", "C", "N")],
        params=dict(r_min_um=3.0, min_comp_um2=50.0, merge_um=10.0),
        notes=["survey mode: no AFM in this field; every spot is a candidate for a new AFM scan"],
    ),
}
