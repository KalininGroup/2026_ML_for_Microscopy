import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hrafm.analysis import preprocess, segment, crop, similarity  # noqa: E402
import make_demo_data  # noqa: E402


def test_demo_frame_segments(tmp_path):
    f = tmp_path / "demo.npy"
    make_demo_data.main(str(f))
    img = preprocess(np.load(f))
    labels, mols = segment(img)
    assert labels.max() >= 3
    assert len(mols) >= 3
    assert all(m.label for m in mols)


def test_similarity_identity():
    rng = np.random.default_rng(1)
    a = rng.random((40, 40)).astype(np.float32)
    assert similarity(a, a) > 0.99


def test_ppafm_ptcda(tmp_path):
    import pytest
    from hrafm import simulate
    if not simulate.ppafm_available():
        pytest.skip("ppafm not installed")
    img = simulate.simulate_smiles(
        "O=C1OC(=O)c2ccc3c4ccc5C(=O)OC(=O)c6ccc(c7ccc1c2c37)c4c56", tmp_path)
    assert img.ndim == 2 and img.shape[0] > 50 and img.shape[1] > 50
    assert float(img.std()) > 0


def test_rgroup_enumeration():
    from hrafm.rank import enumerate_r_groups, ms_check
    c = enumerate_r_groups("[*:1]c1ccc2ccc3cccc4c([*:2])cc1c2c34", max_candidates=99)
    assert len(c) == 36 and not any("*" in s for _, s in c)
    acid = dict(enumerate_r_groups("[*:1]c1ccccc1"))["R1=COOH"]
    assert ms_check(acid)["formula"] == "C7H6O2"  # benzoic acid, not an ester


def test_model_roles(monkeypatch):
    from hrafm.models import pick
    for k in ("HRAFM_MODEL", "HRAFM_MODEL_FAST", "HRAFM_MODEL_HARD"):
        monkeypatch.delenv(k, raising=False)
    assert pick() == "claude-sonnet-5-5"
    assert pick("fast") == "claude-haiku-5-5"
    assert pick("hard") == "claude-opus-5-5"
    monkeypatch.setenv("HRAFM_MODEL_HARD", "claude-fable-5-2")
    assert pick("hard") == "claude-fable-5-2"


def test_usage_log(tmp_path, monkeypatch):
    import importlib, types
    import hrafm.models as m
    monkeypatch.setattr(m, "USAGE_FILE", tmp_path / "u.csv")
    fake = types.SimpleNamespace(model="x", usage=types.SimpleNamespace(input_tokens=10, output_tokens=5))
    m.log_usage(fake, "fast", "test")
    assert "fast,x,test,10,5" in (tmp_path / "u.csv").read_text()


def _rates():
    from hrafm.cost_guard import Rates
    return Rates(input=3, output=15, cache_write_5m=3.75, cache_write_1h=6, cache_read=0.3)


def test_cost_cold_warm_1h():
    from hrafm.cost_guard import actual_cost
    r = _rates()
    cold = {"input_tokens": 100, "output_tokens": 200, "cache_creation_input_tokens": 1000,
            "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 0},
            "cache_read_input_tokens": 0}
    assert abs(actual_cost(cold, r) - (100 * 3 + 200 * 15 + 1000 * 3.75) / 1e6) < 1e-12
    warm = {"input_tokens": 100, "output_tokens": 0, "cache_read_input_tokens": 1000}
    assert abs(actual_cost(warm, r) - (100 * 3 + 1000 * 0.3) / 1e6) < 1e-12
    h1 = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 500,
          "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 500}}
    assert abs(actual_cost(h1, r) - 500 * 6 / 1e6) < 1e-12
    legacy = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 400}
    assert abs(actual_cost(legacy, r) - 400 * 3.75 / 1e6) < 1e-12


def test_worst_case_cold_is_upper_bound():
    from hrafm.cost_guard import worst_case, scenarios
    r = _rates()
    assert worst_case(2000, 1500, 1000, r) > (2000 * 3 + 1000 * 15) / 1e6  # cold write > plain input
    s = scenarios(2000, 1500, 1000, 3, r)
    assert s["optimistic"] < s["expected"] < s["worst"]


def test_ledger_reserve_settle_release(tmp_path):
    from hrafm.cost_guard import Ledger
    L = Ledger(tmp_path / "l.db")
    a = L.reserve("m1", "x", 0.06, daily_cap=0.10)
    assert a and L.reserve("m2", "x", 0.06, daily_cap=0.10) is None  # would exceed the day
    L.settle(a, 0.01)
    assert L.reserve("m2", "x", 0.06, daily_cap=0.10)  # settled for less -> room again
    b = L.reserve("m3", "x", 0.02, daily_cap=0.10); L.release(b)
    assert abs(L.used_today() - 0.07) < 1e-9


def test_pricing_refuses_missing(tmp_path, monkeypatch):
    import json, pytest
    from hrafm import cost_guard
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"models": {"m": {"input": 1, "output": None}}}))
    with pytest.raises(cost_guard.PricingError):
        cost_guard.load_pricing(p)


def test_zahl_log_shape_and_sign():
    import numpy as np
    from hrafm.analysis import zahl_log
    img = np.zeros((64, 64), np.float32); img[30:34, 10:54] = 1.0   # a bright "bond"
    f = zahl_log(img)
    assert f.shape == img.shape and f[32, 32] > f[5, 5]            # bond stays bright


def test_toat_references_parse():
    import csv
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    rows = {r["folder"]: r for r in csv.DictReader(open("references/known_molecules.csv"))}
    assert CalcMolFormula(Chem.MolFromSmiles(rows["TOAT_exp"]["smiles"])) == "C21H9NO3"
    assert CalcMolFormula(Chem.MolFromSmiles(rows["TOAT-Cl-2Br"]["smiles"])) == "C21H6Br2ClNO3"


def test_eval_core_scoring():
    from hrafm import evaluate as E
    # CH3 placeholder on the expert structure must not count against a correct core
    assert E.correct(E.compare("c1cc2ccc3cccc4ccc(c1)c2c34", "Cc1cc2ccc3cccc4ccc(c1)c2c34", "expert"), "expert")
    s = E.compare("c1ccc2ccccc2c1", "c1ccc2c(c1)sc1ccccc12", "expert")
    assert not E.correct(s, "expert") and s["five_ring_ok"] is False
    assert E.wilson(0, 5)[0] == 0 and E.ece([0.9, 0.1], [True, False])[0] < 0.2


def test_scan_window_and_matching():
    import numpy as np
    from skimage.transform import rotate, rescale
    from hrafm.analysis import scan_window, frame_molecules, match_score
    F = np.zeros((200, 200)); yy, xx = np.mgrid[:120, :130]
    F[40:160, 30:160] = 1e5 + 50 * xx + np.exp(-((xx - 65) ** 2 + (yy - 60) ** 2) / 60) * 3e3
    rs, cs = scan_window(F)
    assert 40 <= rs.start <= 45 and 155 <= rs.stop <= 160 and frame_molecules(F)[0].shape[0] < 120
    n = 120; yy, xx = np.mgrid[:n, :n] / n * 18
    tri = sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 1.0) for y, x in [(9, 5), (5, 12), (13, 12)])
    line = sum(np.exp(-((xx - x) ** 2 + (yy - 9) ** 2) / 1.0) for x in [4, 9, 14])
    e = rescale(rotate(tri, 50), 1.5); E = np.zeros((220, 220)); E[20:20 + e.shape[0], 30:30 + e.shape[1]] = e
    assert match_score(E, tri, 0.10)["score"] > match_score(E, line, 0.10)["score"] + 0.1


def test_locate_crop_and_current():
    import numpy as np
    from hrafm.analysis import locate_crop, current_crop, apply_log, preprocess
    yy, xx = np.mgrid[:200, :200]
    raw = 100 * xx + sum(3e4 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 40) for y, x in [(90, 110), (80, 125), (100, 125)])
    png = apply_log(preprocess(raw), (8, 5))[50:140, 70:170]
    loc = locate_crop(png, raw, (8, 5))
    assert (loc["row"], loc["col"]) == (50, 70) and current_crop(raw, loc).shape == png.shape


def test_generator_recovers_side_groups():
    from hrafm.generate import build_pool, canon
    toat = "O=C1c2cccc3c2N2c4c1cccc4C(=O)c1cccc(C3=O)c12"
    truth = canon("O=C1c2cc(Cl)cc3c2N2c4c1cc(Br)cc4C(=O)c1cc(Br)cc(C3=O)c12")
    pool = [p["smiles"] for p in build_pool([toat], {"C", "H", "N", "O", "Cl", "Br"}, image_extent=13.0,
                                            exclude_label="TOAT-Cl-2Br", edge_count=3, edge_groups=["Cl", "Br"])]
    assert truth in pool[:8]
    from hrafm.agent import _exclude_label
    assert _exclude_label("x/CPTsample/Cu111-CPT-TI110-Xp-McBSP-FreqXLogr8.png") == "CTP-TI-110"


def test_cleanup_grids_keeps_pngs(tmp_path, monkeypatch):
    from hrafm import simulate
    def fake_xyz(xyz, workdir, box, **kw):          # stands in for ppafm: writes grids + a df png
        d = workdir / "Q-0.05K0.25" / "Amp1.00"; d.mkdir(parents=True)
        for f in ("FFLJ_x.xsf", "OutFz.npy", "df.xsf", "df_000.png"):
            (d / f).write_bytes(b"x" * 10)
        (workdir / "params.ini").write_text("p")
        return np.ones((60, 60), np.float32)
    monkeypatch.setattr(simulate, "simulate_xyz", fake_xyz)
    img = simulate.simulate_smiles("c1ccccc1", tmp_path / "a")          # default: grids deleted
    left = {f.name for f in (tmp_path / "a").rglob("*") if f.is_file()}
    assert img.shape == (60, 60) and "df_000.png" in left and "params.ini" in left
    assert not any(n.endswith((".xsf", ".npy")) for n in left)
    simulate.simulate_smiles("c1ccccc1", tmp_path / "b", keep_grids=True)  # --keep-grids: untouched
    assert len(list((tmp_path / "b").rglob("*.xsf"))) == 2
    monkeypatch.setattr(simulate, "KEEP_GRIDS", True)                    # module switch used by run_eval
    simulate.simulate_smiles("c1ccccc1", tmp_path / "c")
    assert len(list((tmp_path / "c").rglob("*.npy"))) == 1


def test_build_pool_drops_wrong_sizes():
    from hrafm.generate import build_pool, canon
    els = {"C", "H", "N", "O"}
    full = build_pool(["c1ccccc1"], els, image_extent=14.0, max_size_err=None)
    cut = build_pool(["c1ccccc1"], els, image_extent=14.0)
    assert len(cut) >= 3 and all(d["size_err"] <= 0.4 for d in cut)
    assert any(d["size_err"] > 0.4 for d in full) and len(cut) < len(full)
    assert canon("c1ccccc1") not in [d["smiles"] for d in cut]          # 5 A benzene vs 14 A image
    # fewer than 3 would survive -> nothing dropped
    tiny = build_pool(["c1ccccc1"], els, image_extent=14.0, use_library=False)
    assert canon("c1ccccc1") in [d["smiles"] for d in tiny]
    assert len(tiny) == len(build_pool(["c1ccccc1"], els, image_extent=14.0, use_library=False, max_size_err=None))
    # unknown image size -> no cut
    assert len(build_pool(["c1ccccc1"], els, image_extent=None)) == len(build_pool(["c1ccccc1"], els, max_size_err=None))


def test_size_hint_in_prompt_text():
    from hrafm.generate import size_hint
    img = np.zeros((100, 200), np.float32); img[40:60, 50:150] = 1
    t = size_hint(img, 0.1)
    assert "20.0 A wide x 10.0 A high" in t and "2.4 A" in t and "spans roughly" in t
    assert size_hint(img, None) == ""


def test_label_mask_removes_burned_in_text(tmp_path):
    from PIL import Image, ImageDraw
    from hrafm.io import load_image, label_box
    rng = np.random.default_rng(0)
    g = (100 + 20 * rng.random((120, 140))).astype(np.uint8)
    g[50:70, 60:80] = 220                                   # the "molecule" (grey, must survive)
    rgb = np.stack([g] * 3, -1)
    im = Image.fromarray(rgb); ImageDraw.Draw(im).text((5, 100), "-33.80 A", fill=(255, 0, 0))
    f = tmp_path / "x-Xp-McBSP-FreqXLogr8.png"; im.save(f)
    r0, r1, c0, c1 = label_box(np.asarray(im))
    assert r0 >= 95 and c0 <= 5 and c1 < 70                  # box sits on the text, bottom-left
    raw, masked = load_image(f, mask_text=False), load_image(f)
    assert raw[r0:r1, c0:c1].std() > 5                       # text visible before
    assert masked[r0:r1, c0:c1].std() == 0 and 100 <= masked[r0, c0] <= 120   # flat, background median
    assert np.array_equal(masked[50:70, 60:80], raw[50:70, 60:80])           # molecule untouched
    gray_only = tmp_path / "g.png"; Image.fromarray(rgb).save(gray_only)
    assert label_box(np.asarray(Image.open(gray_only).convert("RGB"))) is None


def test_no_current_skips_current_map(tmp_path, monkeypatch):
    from hrafm import agent, analysis
    d = tmp_path / "TOAT_exp"; d.mkdir()
    png = d / "Au111-COR-TOAT182-Xp-McBSP-FreqXLogr8.png"
    for f in (png, d / "Au111-COR-TOAT182-Xp-McBSP-Freq.nc", d / "Au111-COR-TOAT182-Xp-ITunnel.nc"):
        f.write_bytes(b"")
    monkeypatch.setattr(agent, "load_image", lambda p, *a, **k: np.random.default_rng(0).random((60, 60)))
    monkeypatch.setattr(analysis, "locate_crop", lambda *a, **k: {"score": 0.9, "row": 0, "col": 0})
    monkeypatch.setattr(analysis, "current_crop", lambda *a, **k: np.ones((60, 60)))
    seen = []
    monkeypatch.setattr(agent, "analyse_molecule", lambda exp, desc, out, **kw: seen.append(kw["current"]) or {})
    assert agent.run_frame(png, tmp_path / "o", dx=0.1)[0]["agent"]["used_current"] is True
    assert agent.run_frame(png, tmp_path / "o", dx=0.1, use_current=False)[0]["agent"]["used_current"] is False
    assert seen[0] is not None and seen[1] is None


def test_planarity_filter():
    import csv
    from hrafm.generate import is_planar, build_pool, canon
    bad = "C1=Cc2cccc3c2C2C1=Cc1ccc4c5c(cc(c2c15)C3)C1Cc2ccccc2C1=C4"
    assert not is_planar(bad)
    refs = {r["folder"]: r["smiles"] for r in csv.DictReader(open(ROOT / "references/known_molecules.csv"))}
    for k in ("H2Pc", "TOAT_exp", "TOAT-Cl-2Br"):
        assert is_planar(refs[k]), k
    assert is_planar("Cc1ccc2ccccc2c1")                      # CH3 side group: sp3 but acyclic -> fine
    pool = [d["smiles"] for d in build_pool([bad, "c1ccc2ccccc2c1"], {"C", "H"}, 10.0, use_library=False)]
    assert canon(bad) not in pool and canon("c1ccc2ccccc2c1") in pool
    assert canon(bad) in [d["smiles"] for d in build_pool([bad], {"C", "H"}, 10.0, use_library=False,
                                                           planar_only=False, max_size_err=None)]


def test_check_chemistry_rejects_fragments():
    from hrafm.rank import check_chemistry
    ok, why = check_chemistry("c1ccc2c(c1)c1ccccc1c1ccccc21.C")
    assert not ok and "fragment" in why
    assert check_chemistry("c1ccc2c(c1)c1ccccc1c1ccccc21")[0]


def test_reserved_slots_for_claude_cores():
    from hrafm.generate import select_for_ranking
    pool = [{"smiles": f"L{i}", "source": "expert:x", "fit": 0.1 + i / 100} for i in range(12)]
    pool += [{"smiles": "V1", "source": "variant:CORE1", "fit": 0.5},
             {"smiles": "V1b", "source": "variant:CORE1", "fit": 0.6},
             {"smiles": "CORE1", "source": "claude", "fit": 0.7},
             {"smiles": "CORE2", "source": "claude", "fit": 0.8}]
    sel = [d["smiles"] for d in select_for_ranking(pool)]
    assert len(sel) == 8 and {"CORE1", "CORE2", "V1"} <= set(sel) and "V1b" not in sel
    assert sel[:5] == ["L0", "L1", "L2", "L3", "L4"]         # rest by fit, pool order kept
    assert [d["smiles"] for d in select_for_ranking(pool[:12])] == [f"L{i}" for i in range(8)]  # no cores


def test_target_cases_csv(tmp_path):
    from hrafm.evaluate import load_target_cases
    f = tmp_path / "meteorite_targets.csv"
    f.write_text("png_path,nc_path,dx_A_per_px\n"
                 "data/raw/x/Meteorite-04/Cu111-Ar5x-734-Xp-McBSP-FreqXLogr8.png,data/raw/x/Meteorite-04/a.nc,0.12\n"
                 ",data/raw/x/Meteorite-02b/b.nc,\n,,\n")
    cases, dx = load_target_cases(f)
    assert [c["case_id"] for c in cases] == ["Cu111-Ar5x-734-Xp-McBSP-FreqXLogr8", "b"]
    assert cases[0]["folder"] == "Meteorite-04" and cases[0]["ref_smiles"] == "" and cases[1]["image"] == ""
    assert dx == {"Cu111-Ar5x-734-Xp-McBSP-FreqXLogr8.png": 0.12}


def test_claude_core_survives_pool_limit():
    from hrafm.generate import build_pool, select_for_ranking, canon
    core = canon("c1ccc2cc3ccccc3cc2c1")                     # anthracene, 9 A vs 14.7 A image, edge_count 3
    pool = build_pool([core], {"C", "H", "N", "O", "Cl", "Br"}, 14.7, edge_count=3, limit=20)
    assert core in [d["smiles"] for d in pool]
    assert core in [d["smiles"] for d in select_for_ranking(pool)]


def test_allow_nonplanar_flag_reaches_generator(tmp_path, monkeypatch):
    import subprocess
    from hrafm import agent
    png = tmp_path / "F" / "x-Xp-McBSP-FreqXLogr8.png"; png.parent.mkdir(); png.write_bytes(b"")
    monkeypatch.setattr(agent, "load_image", lambda p, *a, **k: np.zeros((40, 40)))
    real = agent.analyse_molecule
    seen = []
    monkeypatch.setattr(agent, "analyse_molecule", lambda exp, desc, out, **kw: seen.append(kw["planar_only"]) or {})
    agent.run_frame(png, tmp_path / "o", dx=0.1)
    agent.run_frame(png, tmp_path / "o", dx=0.1, planar_only=False)
    assert seen == [True, False]
    import inspect                                           # analyse_molecule hands it to build_pool
    assert "planar_only=planar_only" in inspect.getsource(real)
    h = subprocess.run([sys.executable, str(ROOT / "scripts/run_eval.py"), "--help"], capture_output=True,
                       text=True, cwd=ROOT).stdout
    assert "--allow-nonplanar" in h


def test_tools_list_constant_across_rounds(tmp_path, monkeypatch):
    """v24: thinking signatures are bound to the tools list -> it must not change, even in the final round."""
    import copy
    from types import SimpleNamespace as NS
    from hrafm import agent, simulate
    monkeypatch.setattr(simulate, "ppafm_available", lambda: True)
    monkeypatch.setattr(simulate, "simulate_smiles", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no sim")))
    monkeypatch.setattr(agent, "log_usage", lambda *a, **k: None)
    calls = []

    class FakeGuard:
        def create(self, tracker, **kw):
            calls.append(copy.deepcopy({k: kw.get(k) for k in ("tools", "tool_choice")}))
            tool = NS(type="tool_use", id=f"t{len(calls)}", name="simulate_and_compare", input={"smiles": "c1ccccc1"},
                      model_dump=lambda: {})
            text = NS(type="text", text='{"smiles": "c1ccccc1"}', model_dump=lambda: {})
            final = "tool_choice" in kw
            return NS(content=[text] if final else [tool], stop_reason="end_turn" if final else "tool_use")

    for gen in (False, True):
        calls.clear()
        agent.analyse_molecule(np.zeros((40, 40), np.float32), {}, tmp_path / f"g{gen}", max_rounds=2,
                               guard=FakeGuard(), generator=gen)
        assert len(calls) == 3
        assert all(c["tools"] == calls[0]["tools"] for c in calls) and calls[0]["tools"]
        assert calls[-1]["tool_choice"] == {"type": "none"} and calls[0]["tool_choice"] is None


def test_clopper_pearson_and_chance():
    from hrafm.evaluate import clopper_pearson, chance_top1
    assert clopper_pearson(0, 15) == (0.0, 0.218)
    lo, hi = clopper_pearson(8, 15)
    assert 0.26 < lo < 0.27 and 0.78 < hi < 0.79
    assert abs(chance_top1(["a", "a", "b", "b"]) - 1 / 3) < 1e-9


def test_platt_scaling_shrinks_overconfidence():
    from hrafm.evaluate import platt_fit, platt_apply, ece
    conf = [0.99] * 6 + [0.95] * 6
    hit = [True, True, False, False, False, False] + [False] * 6
    a, b = platt_fit(conf, hit)
    cal = platt_apply(conf, a, b)
    assert all(0 < c < 0.9 for c in cal)
    assert ece(cal, hit)[0] < ece(conf, hit)[0]


def test_match_overlay_recovers_own_simulation():
    from hrafm.analysis import match_overlay
    rng = np.random.default_rng(1)
    sim = np.zeros((60, 60)); sim[20:40, 25:35] = 1; sim += 0.01 * rng.random((60, 60))
    exp = np.zeros((80, 80)); exp[30:50, 35:45] = 1
    o = match_overlay(exp, sim, exp_dx=0.15, angle=0, mirror=False)
    assert o["score"] > 0.9 and o["exp"].shape == o["sim"].shape == o["diff"].shape


def test_physics_margin_from_softmax(tmp_path):
    import json as _j
    import final_report as FR
    s = np.array([0.80, 0.75, 0.60]); p = np.exp((s - s.max()) / FR.T_RANK); p /= p.sum()
    f = tmp_path / "p.jsonl"
    f.write_text(_j.dumps({"case_id": "a", "candidates": [{"smiles": "C", "p": float(x)} for x in p]}) + "\n"
                 + _j.dumps({"case_id": "b", "candidates": [{"smiles": "C", "p": 1.0}]}) + "\n")
    m = FR.physics_margin(f)
    assert abs(m["a"] - 0.05) < 1e-9 and np.isnan(m["b"])
    assert FR.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0


def test_export_structures(tmp_path):
    import json as _j
    import export_structures as X
    run = tmp_path / "runA"; run.mkdir()
    (run / "predictions.jsonl").write_text("\n".join(_j.dumps(d) for d in [
        {"case_id": "ok-1", "candidates": [{"smiles": "c1ccccc1O", "p": 0.9}, {"smiles": "C", "p": 0.1}]},
        {"case_id": "bad-2", "candidates": [{"smiles": "C1CC", "p": 1.0}]},
        {"case_id": "none-3", "candidates": []}]) + "\n")
    rows = X.export([run / "predictions.jsonl"], tmp_path / "out")
    st = {r["case_id"]: r["status"] for r in rows}
    assert st["ok-1"] == "ok" and st["bad-2"].startswith("failed") and st["none-3"].startswith("failed")
    xyz = (tmp_path / "out/runA/ok-1.xyz").read_text().splitlines()
    assert int(xyz[0]) == 13 and len(xyz) == 15                       # phenol C6H6O, 3-D coordinates
    from rdkit import Chem
    m = next(Chem.SDMolSupplier(str(tmp_path / "out/runA/ok-1.sdf"), removeHs=False))
    assert m.GetNumAtoms() == 13 and m.GetProp("smiles") == "c1ccccc1O"
    assert (tmp_path / "out/index.csv").exists()


def test_meteorite_report_rows_and_markdown():
    import meteorite_report as mr
    targets = [{"folder": "Meteorite-03", "png": "Cu111-Ar5x-704-Xp-McBSP-FreqXLogr8r5.png"}]
    preds = [{"case_id": "Cu111-Ar5x-704-Xp-McBSP-FreqXLogr8r5",
              "candidates": [{"smiles": "c1ccccc1C", "p": 0.5}],
              "pool": [{"smiles": "c1ccccc1C", "extent_A": 5.9}],
              "evidence": {"core": "unresolved", "side_groups": [{"status": "unresolved"}], "heteroatoms": "absent"},
              "confidence": {"whole": 0.03}, "abstain": True}]
    rows = mr.make_rows(preds, targets)
    r = rows[0]
    assert (r["folder"], r["scan"], r["formula"], r["heavy"], r["extent_A"]) == ("Meteorite-03", "704", "C7H8", 7, 5.9)
    assert r["abstain"] == "yes" and r["evidence"].startswith("core unresolved")
    md = mr.to_markdown(rows, "results/eval/x")
    assert "| Meteorite-03 | 704 |" in md and "abstained on 1/1" in md
    empty = mr.make_rows([{"case_id": preds[0]["case_id"], "candidates": []}], targets)[0]
    assert empty["abstain"] == "no output" and empty["heavy"] is None


def test_demo_replay_runs(capsys):
    import pytest
    import demo_replay as D
    if not (D.RUN / "predictions.jsonl").exists() or not D.CASES.exists():
        pytest.skip("night_A2_test results not on this machine")
    assert D.main(["--fast", "--no-figure", "--no-open"]) == 0
    out = capsys.readouterr().out
    for s in ("proposes carbon cores", "candidate pool", "ppafm simulates", "Final answer", "--estimate"):
        assert s in out
    assert "CORRECT" in out                                  # default case is a correct H2Pc


def test_electrostatics_config(tmp_path, monkeypatch):
    """v1.1: default = v1.0 (point charges, monopole tip, q=-0.05); LJ-only and tip options are configurable."""
    from hrafm import simulate
    cmds = []
    monkeypatch.setattr(simulate, "ppafm_available", lambda: True)
    monkeypatch.setattr(simulate.subprocess, "run",
                        lambda cmd, **k: cmds.append(cmd) or type("R", (), {"returncode": 0})())
    monkeypatch.setattr(simulate, "_load_stack", lambda w: (np.zeros((12, 5, 5), np.float32), 0.1))
    xyz = tmp_path / "m.xyz"; xyz.write_text("1\n\n6 10 10 10 +0.1\n")

    def run(**kw):
        cmds.clear(); simulate.simulate_xyz(xyz, tmp_path / str(len(list(tmp_path.iterdir()))), (20, 20), **kw)
        el = [c for c in cmds if c[0] == "ppafm-generate-elff-point-charges"]
        scan = next(c for c in cmds if c[0] == "ppafm-relaxed-scan")
        return el, scan[scan.index("-q") + 1]

    el, q = run()
    assert el and el[0][el[0].index("--tip") + 1] == "s" and q == "-0.05"          # v1.0 default
    el, q = run(electrostatics=False)
    assert not el and q == "0.0"                                                   # LJ-only
    el, q = run(q=-0.1, tip="dz2")
    assert el[0][el[0].index("--tip") + 1] == "dz2" and q == "-0.1"
    monkeypatch.setattr(simulate, "ELECTROSTATICS", False)
    el, q = run()
    assert not el and q == "0.0"                                                   # module switch


def test_bridged_variants_put_toat_in_pool():
    """v1.1: a triphenylene core yields TOAT (N-centred, 3 x C=O bridged triangulene) only with bridged=True."""
    from hrafm import generate as G
    toat = G.canon("O=C1c2cccc3c2N2c4c1cccc4C(=O)c1cccc(C3=O)c12")
    tp = "c1ccc2c(c1)c1ccccc1c1ccccc21"
    on = {d["smiles"]: d for d in G.build_pool([tp], {"C", "H", "N", "O"}, use_library=False, bridged=True)}
    off = {d["smiles"] for d in G.build_pool([tp], {"C", "H", "N", "O"}, use_library=False)}
    assert toat in on and on[toat]["source"] == f"bridged:{G.canon(tp)}"
    assert toat not in off                                                    # v1.0 default unchanged
    assert G.triangulene_like(tp) and not G.triangulene_like("c1ccc2ccccc2c1")
    labels = [lab for _, lab in G.bay_bridges(tp)]
    assert sorted(labels) == ["bay bridge CO", "bay bridge NH", "bay bridge O"]   # one symmetry class of bays
    assert all(G.is_planar(s) for s, _ in G.bridged_variants(tp))
    # elements still filtered: no N allowed -> no N-centred triangulenes
    no_n = {d["smiles"] for d in G.build_pool([tp], {"C", "H", "O"}, use_library=False, bridged=True)}
    assert toat not in no_n
