import numpy as np, pandas as pd
from src.config import load_config
from src.data_loader import generate_dataset, scan_folder_layout
from src.pipeline import analyse_dataset, analyse_roi, get_maps
from src.evaluation import all_metrics, hausdorff, boundary_f1, ranking_metrics_per_roi, gt_table, run_validation
from src.reporting import ranking_csv, write_outputs


def test_seg_metrics_known():
    g = np.zeros((20, 20), bool); g[5:15, 5:15] = True
    m = all_metrics(g, g)
    assert m["dice"] == 1 and m["boundary_f1"] == 1 and m["hausdorff95"] == 0
    assert hausdorff(np.roll(g, 3, 0), g) >= 2.5 and boundary_f1(np.roll(g, 10, 0), g) < 1


def test_ranking_metrics_perfect_and_inverted():
    df = pd.DataFrame({"roi_id": ["r"] * 4, "s": [4, 3, 2, 1], "dice": [.9, .7, .5, .2]})
    assert ranking_metrics_per_roi(df, "s").loc[0, "spearman"] == 1.0
    assert ranking_metrics_per_roi(df.assign(s=[1, 2, 3, 4]), "s").loc[0, "pairwise_acc"] == 0.0


def test_end_to_end_2d_and_3d_and_outputs(tmp_path):
    cfg = load_config()
    for nd, shape in ((2, (96, 96)), (3, (24, 40, 40))):
        d = tmp_path / f"s{nd}"
        generate_dataset(d, n_rois=2, ndim=nd, shape=shape, n_variants=4)
        specs = scan_folder_layout(d)
        res = analyse_dataset(specs, cfg)
        assert len(res["scores"]) == 8 and res["scores"]["composite"].notna().all()
        out = write_outputs(res, cfg, specs, tmp_path / f"o{nd}")
        assert list(pd.read_csv(out["ranking"]).columns) == ["file"] and len(pd.read_csv(out["ranking"])) == 8
        maps = get_maps(specs[0].load(cfg), cfg)
        assert maps["disagreement"].shape == shape
        gt = gt_table(specs, cfg)
        assert len(run_validation(res["scores"], gt, cfg)) > 5


def test_no_ground_truth_leakage(tmp_path):
    cfg = load_config()
    generate_dataset(tmp_path, n_rois=1, ndim=2, n_variants=4)
    s = scan_folder_layout(tmp_path)[0]
    a = pd.DataFrame(analyse_roi(s.load(cfg), cfg))
    open(s.gt_path, "wb").write(b"corrupted")        # destroying GT must not change inference
    b = pd.DataFrame(analyse_roi(s.load(cfg), cfg))
    pd.testing.assert_frame_equal(a, b)
    import pytest
    roi = s.load(cfg); roi.gt = np.zeros(roi.image.shape, bool)
    with pytest.raises(AssertionError):
        analyse_roi(roi, cfg)
