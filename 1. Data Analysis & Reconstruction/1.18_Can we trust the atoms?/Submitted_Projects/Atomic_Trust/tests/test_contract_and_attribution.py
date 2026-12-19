import numpy as np

from trust118 import contract, evaluate


def test_contract_round_trip_through_official_evaluator(tmp_path):
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.prepare import demo
    ds = demo(tmp_path / "demo")
    rows = []
    for r in read_manifest(ds, "test"):
        _, xy = read_sample(ds, r)
        empty = r["image_id"].endswith("noise-2")  # exercise the blank-coordinate row
        rows.append(dict(image_id=r["image_id"], xy=np.empty((0, 2)) if empty else xy + 0.3,
                         confidence=np.ones(0 if empty else len(xy)), image_confidence=0.0 if empty else 0.9,
                         method="test"))
    pred = contract.write_predictions(tmp_path / "pred.csv", rows)
    s = contract.official_evaluate(ds, pred, tmp_path / "eval", split="test")
    a = s["methods"]["participant"]["all_images"]
    assert a["n_images"] == len(rows)
    sel = s["methods"]["participant"]["selective"]
    assert sel[-1]["coverage"] == 1.0
    # empty images get the lowest confidence: the 50 % point accepts no failure
    assert sel[1]["accepted_failure_rate"] == 0.0


def test_attribution_labels():
    ref = np.array([[10.0, 10], [20, 10], [30, 10], [40, 10]])
    det0 = ref.copy()
    raw = np.array([[10.0, 10], [20, 10], [55, 55]])  # misses cols 3, 4; one false detection
    enh = np.array([[10.0, 11.2], [30, 10], [70, 70]])  # destroys col 2, rescues col 3, shifts col 1
    a = evaluate.attribution(ref, det0, raw, enh)
    assert a["rescued"] == 1 and a["destroyed"] == 1 and a["lost_to_noise"] == 1
    assert a["shifted"] == 1 and a["invented"] == 1 and a["fp_removed"] == 1


def test_agreement_is_symmetric_and_bounded():
    a = np.array([[0.0, 0], [5, 5]])
    b = np.array([[0.5, 0], [9, 9], [20, 20]])
    assert evaluate.agreement_f1(a, b) == evaluate.agreement_f1(b, a) == 2 / 5
    assert evaluate.agreement_f1(np.empty((0, 2)), np.empty((0, 2))) == 1.0
