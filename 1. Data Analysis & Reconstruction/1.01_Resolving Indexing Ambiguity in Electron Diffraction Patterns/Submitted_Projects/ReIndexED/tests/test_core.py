import numpy as np
import pytest

from reindexed import ambiguity, merge, pseudosym, validity
from reindexed.config import Cell, Experiment
from reindexed.signal import IntensityTable

CELL, EXP = Cell(), Experiment()
T = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])


def test_pseudosym_finds_T_from_metric_only():
    ops = pseudosym.detect(CELL, exp=EXP)
    assert len(ops) == 1
    P = ops[0].matrix
    assert round(np.linalg.det(P)) == 1
    group = pseudosym.metric_symmetry(CELL)
    assert len(group) == 4                                     # 2/m lattice holohedry
    same = pseudosym.canonical(np.array([[1, 2, 3]]) @ P.T, group) == \
        pseudosym.canonical(np.array([[1, 2, 3]]) @ T.T, group)
    assert same.all()
    assert ops[0].distortion < 0.01 and ops[0].max_shift_px < 1.0


def test_T_is_an_involution_and_nearly_preserves_the_metric():
    assert (T @ T == np.eye(3, dtype=int)).all()
    G = CELL.reciprocal_metric
    assert np.linalg.norm(T.T @ G @ T - G) / np.linalg.norm(G) < 0.005


def test_no_pseudo_symmetry_for_a_generic_cell():
    assert pseudosym.detect(Cell(10.0, 7.0, 13.0, 90, 101.0, 90)) == []


def test_canonical_keys_round_trip():
    H = np.array([[1, -2, 3], [-1, 2, -3], [3, 2, 1], [0, 0, 5]])
    group = pseudosym.metric_symmetry(CELL)
    k = pseudosym.canonical(H, group)
    assert k[0] == k[1]                         # Friedel mates share a key
    assert (pseudosym.decode(pseudosym.encode(H)) == H).all()


def test_theta_series_matches_enumeration():
    r = validity.theta_check(CELL, 1.0)
    assert abs(r["relative_deficit"]) < 1e-6


def test_lorentz_precession_factor():
    g = np.array([0.1, 0.5, 1.0])
    L = merge.lorentz_precession(g, EXP)
    R0 = EXP.r0
    assert np.allclose(L, g * np.sqrt(1 - (g / (2 * R0)) ** 2))
    assert (np.diff(L) > 0).all()


def test_hklf4_format(tmp_path):
    m = merge.Merged(np.array([[1, 0, 0], [-2, 1, 3]]), np.array([123.4, 5000.0]),
                     np.array([2.0, 10.0]), np.array([2, 3]), np.array([0.1, 0.4]), {})
    f = merge.write_hklf4(tmp_path / "x.hkl", m)
    lines = (tmp_path / "x.hkl").read_text().splitlines()
    assert all(len(line) == 28 for line in lines)
    assert lines[-1].split() == ["0", "0", "0", "0.00", "0.00"]
    assert lines[0][:12] == "  -2   1   3"
    assert abs(float(lines[0][12:20]) - 9999.0) < 0.01
    assert abs(f - 9999.0 / 5000.0) < 1e-9


def _synthetic_tables(n_frames, n_refl, pair_corr, noise, seed):
    """Frames indexed at random as h or T h; intensities depend on the true h only."""
    rng = np.random.default_rng(seed)
    H, G = CELL.hkl_table(1.2)
    g = np.linalg.norm(G, axis=1)
    group = pseudosym.metric_symmetry(CELL)
    keys = pseudosym.canonical(H, group)
    uk, inv = np.unique(keys, return_inverse=True)
    invT = np.searchsorted(uk, pseudosym.canonical(H @ T.T, group))
    base = rng.exponential(1.0, len(uk))
    F = base.copy()
    pair = np.full(len(uk), -1)
    pair[inv] = invT
    for i in range(len(uk)):
        if pair[i] > i:
            F[pair[i]] = pair_corr * base[i] + (1 - pair_corr) * base[pair[i]]
    F = F[inv] * np.exp(-1.5 * g ** 2)            # resolution falloff, as in real data
    tabs, truth = [], []
    for f in range(n_frames):
        idx = rng.choice(len(H), n_refl, replace=False)
        I = F[idx] * np.exp(rng.normal(0, 0.3)) * np.exp(rng.normal(0, noise, n_refl))
        flip = bool(rng.random() < 0.5)
        hkl = H[idx] @ T.T if flip else H[idx]
        z = np.zeros(n_refl)
        tabs.append(IntensityTable(f"f{f}", hkl, I, 0.05 * I + 0.01, z, z, g[idx], z, np.ones(n_refl, bool)))
        truth.append(flip)
    return tabs, np.array(truth), group


@pytest.mark.parametrize("n_frames,n_refl,noise,min_acc", [(120, 60, 0.3, 0.97), (150, 40, 0.5, 0.9)])
def test_ambiguity_resolution_on_synthetic_frames(n_frames, n_refl, noise, min_acc):
    tabs, truth, group = _synthetic_tables(n_frames, n_refl, 0.36, noise, seed=n_refl)
    dec, info = ambiguity.resolve(tabs, T, group, n_boot=30)
    got = np.array([d.flip for d in dec])
    consistency = max((got == truth).mean(), (got != truth).mean())
    assert consistency >= min_acc
    stable = np.array([d.stability >= 0.8 for d in dec])
    agree = (got == truth) if (got == truth).mean() > 0.5 else (got != truth)
    assert agree[stable].mean() >= 0.97                     # stable decisions are right


def test_frame_flags():
    d = ambiguity.Decision("f", False, 1.0, 0.6, 0.5, 10, 0.3, 0.2, 0.5, 0.4, 0.1, 0.3)
    flags = validity.frame_flags({"chance_corrected": 0.1, "zone_angle_deg": 1.0}, d)
    assert set(flags) == {"weak-indexing", "zone-axis-dynamical", "unstable-AB", "low-margin-AB",
                          "small-overlap", "rank-disagrees"}


def test_frame_ids_stay_unique_when_files_share_a_prefix(tmp_path):
    from reindexed import io
    names = ["1765270321717_0-th0_raw.tiff", "1765270321717_1-th0_raw.tiff", "x.tif", "x.tiff"]
    ids = io.unique_ids([tmp_path / n for n in names])
    assert len(set(ids)) == 4 and ids[0] == "1765270321717_0-th0_raw"


def test_hklf4_skips_nan_and_caps_sigma(tmp_path):
    m = merge.Merged(np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]]), np.array([10.0, np.nan, 1.0]),
                     np.array([1.0, 1.0, 1e9]), np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]), {})
    merge.write_hklf4(tmp_path / "x.hkl", m)
    lines = (tmp_path / "x.hkl").read_text().splitlines()
    assert len(lines) == 3 and all(len(line) == 28 for line in lines)
    assert "nan" not in "".join(lines).lower()


def test_markdown_survives_missing_numbers():
    from reindexed.report import markdown
    summ = {"cell": {"a": 1, "b": 1, "c": 1, "beta": 90}, "merge_symmetry": "metric",
            "lorentz_correction": True, "pseudo_symmetry": [],
            "frames": {"total": 1, "kept_by_quality_gate": 1, "indexed": 1, "with_ab_decision": 1,
                       "excluded_from_merge": 0},
            "indexing": {"median_rms_px": None, "median_indexed_fraction": None, "median_chance_corrected": None},
            "calibration": {}, "ambiguity": {},
            "merging": {"cc_half": {"cc_half": None, "cc_half_sd": None, "shells": [
                {"g_min": 0.1, "g_max": 0.2, "d_max": None, "d_min": 5.0, "cc_half": None}]},
                "completeness": {"completeness": None, "g_max": None}, "theta_check": {},
                "n_observations": 3, "n_unique": 2, "mean_multiplicity": None, "mean_i_over_sigma": None,
                "frames_merged": 1}}
    text = markdown(summ, [])
    assert "CC½ –" in text


def test_blank_frame_does_not_inflate_sigma():
    # 20 frames agree on 50 reflections; one nearly blank frame gets a scale close to 0,
    # so its I/scale is huge. Its weight is tiny, and so must be its effect on sigma.
    rng = np.random.default_rng(3)
    nk, good = 50, 20
    J0 = rng.gamma(2.0, 50.0, nk)
    fr, key, I, sg = [], [], [], []
    for f in range(good + 1):
        for k in range(nk):
            s = 5.0
            val = rng.normal(J0[k], s) if f < good else rng.normal(0.0, s) + 0.5
            fr.append(f); key.append(k); I.append(val); sg.append(s)
    obs = merge.Observations(np.array(fr), np.array(key), np.array(I), np.array(sg),
                             np.linspace(0.2, 1.2, len(I)), np.ones(len(I)))
    keys = pseudosym.encode(np.stack([np.arange(nk), np.zeros(nk), np.ones(nk)], 1))
    m = merge.scale_and_merge([f"f{i}" for i in range(good + 1)], keys, obs)
    assert m.scales[f"f{good}"] < 0.05
    expected = 5.0 / np.sqrt(good)
    assert np.median(m.sigma) < 3 * expected
    assert np.median(m.I / m.sigma) > 10


def test_remerge_from_csv(tmp_path):
    from reindexed import pipeline
    rng = np.random.default_rng(5)
    H = np.array([[h, k, l] for h in range(-3, 4) for k in range(0, 3) for l in range(-3, 4)
                  if (h, k, l) != (0, 0, 0)])
    J0 = rng.gamma(2.0, 50.0, len(H))
    frames = [f"f{i}" for i in range(12)]
    with open(tmp_path / "frames.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,ab_choice,excluded,flags,zone_angle_deg\n")
        for i, f in enumerate(frames):
            fh.write(f"{f},h,{'unstable A/B decision' if i == 11 else ''},,10.0\n")
    with open(tmp_path / "unmerged.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,h,k,l,I,sigma,g,s_ratio,observed,reindexed\n")
        for f in frames:
            for h, j in zip(H, J0):
                fh.write(f"{f},{h[0]},{h[1]},{h[2]},{rng.normal(j, 5):.3f},5.000,0.5000,0.100,1,0\n")
    summ = {"frames": {"total": 12, "kept_by_quality_gate": 12, "indexed": 12, "with_ab_decision": 12,
                       "excluded_from_merge": 1},
            "indexing": {"median_rms_px": 1.0, "median_indexed_fraction": 0.5, "median_chance_corrected": 0.5},
            "ambiguity": {}, "cell": {"a": 1, "b": 1, "c": 1, "beta": 90},
            "merge_symmetry": "metric", "lorentz_correction": True, "pseudo_symmetry": [],
            "calibration": {}}
    (tmp_path / "report.json").write_text(__import__("json").dumps(summ), encoding="utf-8")
    st = pipeline.remerge(tmp_path, tmp_path / "x.hkl", CELL, EXP, pipeline.Params(glide="none"),
                          log=lambda *_: None)
    assert st["frames_merged"] == 11
    assert st["median_i_over_sigma"] > 5
    assert (tmp_path / "x.hkl").read_text().strip().endswith("0.00    0.00")
    assert "remerge" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_setting_check_reads_the_c_glide():
    rng = np.random.default_rng(11)
    H = np.array([[h, 0, l] for h in range(-6, 7) for l in range(-6, 7) if (h, l) != (0, 0)])
    I = np.where(H[:, 2] % 2 == 1, rng.normal(0, 1, len(H)), rng.gamma(2.0, 10.0, len(H)))
    sig = np.ones(len(H))
    grp = pseudosym.metric_symmetry(CELL)
    st = validity.setting_check(H, I, sig, T, grp, "c")
    assert st["decided"] and not st["flip_all"] and st["z"] > 3
    st2 = validity.setting_check(H @ T.T, I, sig, T, grp, "c")      # every frame mislabelled
    assert st2["decided"] and st2["flip_all"]


def test_remerge_relabels_to_the_glide_setting(tmp_path):
    from reindexed import pipeline
    rng = np.random.default_rng(8)
    Hs = np.array([[h, k, l] for h in range(-7, 8) for k in range(0, 2) for l in range(-7, 8)
                   if (h, k, l) != (0, 0, 0)])
    J0 = np.where((Hs[:, 1] == 0) & (Hs[:, 2] % 2 == 1), 0.0, rng.gamma(2.0, 50.0, len(Hs)))
    frames = [f"f{i}" for i in range(10)]
    with open(tmp_path / "frames.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,ab_choice,excluded,flags,zone_angle_deg\n")
        for f in frames:
            fh.write(f"{f},h,,,10.0\n")
    with open(tmp_path / "unmerged.csv", "w", encoding="utf-8") as fh:
        fh.write("frame,h,k,l,I,sigma,g,s_ratio,observed,reindexed\n")
        for f in frames:
            for h, j in zip(Hs @ T.T, J0):                    # stored in the swapped setting
                fh.write(f"{f},{h[0]},{h[1]},{h[2]},{rng.normal(j, 5):.3f},5.000,0.5000,0.100,1,0\n")
    summ = {"frames": {"total": 10, "kept_by_quality_gate": 10, "indexed": 10, "with_ab_decision": 10,
                       "excluded_from_merge": 0},
            "indexing": {"median_rms_px": 1.0, "median_indexed_fraction": 0.5, "median_chance_corrected": 0.5},
            "ambiguity": {"n_flipped": 0}, "cell": {"a": 1, "b": 1, "c": 1, "beta": 90},
            "merge_symmetry": "metric", "lorentz_correction": True, "pseudo_symmetry": [], "calibration": {}}
    (tmp_path / "report.json").write_text(__import__("json").dumps(summ), encoding="utf-8")
    st = pipeline.remerge(tmp_path, tmp_path / "x.hkl", CELL, EXP, pipeline.Params(), log=lambda *_: None)
    assert st["setting"]["flipped_all"] and st["setting"]["z"] > 3
    rep = __import__("json").loads((tmp_path / "report.json").read_text())
    assert rep["ambiguity"]["n_flipped"] == 10
    # running it again finds the data already in the glide setting
    st2 = pipeline.remerge(tmp_path, tmp_path / "x.hkl", CELL, EXP, pipeline.Params(), log=lambda *_: None)
    assert not st2["setting"].get("flipped_all") and st2["setting"]["z"] > 3
