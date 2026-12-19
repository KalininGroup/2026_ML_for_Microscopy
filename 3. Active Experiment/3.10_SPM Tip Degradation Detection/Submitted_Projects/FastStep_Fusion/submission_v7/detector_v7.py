# -*- coding: utf-8 -*-
"""Submission Detector v7 for Challenge 3.10 (SPM tip degradation detection).

NumPy/SciPy-only inference (no PyTorch, no scikit-learn, no joblib at inference time), deterministic, strictly causal.

Pipeline per line y:
  * v6 feature pipeline (batched NumPy/SciPy): apparent log-radius lr + 12 rung
    levels + sigma (scipy.ndimage opening, identical to v6 lr_rich), high-frequency
    sharpness, trdiff, zstd -> OnlineFeatures (105) + OnlineLevelFeatures (53);
    p_v6(y) = max(det_synth_v2, det_synth_v3) via exported HistGBDT (FastHGB).
  * FastStep physics branch p_fast(y) (faststep.py, frozen).
  * raw-row features (online_raw) and abrupt signals (fast_abrupt) for the
    trigger-aligned classifier.
  * synthseq streaming branch (SynthSeqDetector, 5-class MLP on causal row-sequence
    features) -> class_probs_seq(y); evidence raw_seq(y) = log(sum(probs[1:])/probs[0]).
  * ghost_solo streaming branch (GhostExpert, synth-strip-trained double-tip ghost
    model ghost_model_synth0) -> raw_gsolo(y) logit.
  * Fusion2 (fusion2.py): E(y) = max(e_base, e_seq, e_gsolo) with
      e_base  = max(p_v6/tau_v6, p_fast/tau_fast),
      e_seq   = tau_E + (raw_seq - q_seq)    if raw_seq >= q_seq for k_seq consecutive lines,
      e_gsolo = tau_E + (raw_gsolo - q_gsolo) if raw_gsolo >= q_gsolo AND
                                                cummax_{t<=y} e_base(t) >= b0_gsolo,
      p_deg(y) = clip(E(y) * scale, 0, 1) for y >= 103, else 0.
    TAU = tau_p = 0.199434606942551 is the official pooled-40 clean calibration of
    this score (fusion2_calib.json).
At the last line: trigger-aligned 4-class classifier (anchor = first y with
p_deg >= TAU, else argmax; clamped [103, 1020]); probs[0] = 1 - p_deg,
probs[1:] = p_deg * q.
finalize(): recon_v7 shape-constrained radius fit + Villarrubia erosion surface;
raw radius curve = exported radius_v1 + radius_v2 HistGBDT on numpy radius
features (bit-identical to the pandas/joblib v6 path).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import detector_core as dc  # noqa: E402
from online_feats import OnlineFeatures  # noqa: E402
from online_levels import OnlineLevelFeatures  # noqa: E402
import faststep as fsmod  # noqa: E402
from fast_abrupt import FastAbrupt  # noqa: E402
from online_raw import RawRowFeatures, RAW_SIGNAL_NAMES, N_RAW  # noqa: E402
from online_expert import ExpertRows  # noqa: E402
from classifier_features import H_NAMES  # noqa: E402
import hgb_fast as hf  # noqa: E402
import export_gbdt as eg  # noqa: E402
import fusion2 as fusion2mod  # noqa: E402
from synthseq.stream import SynthSeqDetector  # noqa: E402
import ghost as ghostmod  # noqa: E402
import classifier_features as cf  # noqa: E402
import classifier as clsmod  # noqa: E402
import classifier2 as cls2mod  # noqa: E402
import v6_cls as v6clsmod  # noqa: E402
import recon_v7 as recon  # noqa: E402

MIN_ONSET = 103
R0_DEFAULT = 2.0
TAU_ANCHOR_V6 = 0.9894  # v6 det-v1 anchor threshold (for x_v6_last_q features)
TAU_BASE = 0.9902673959732057  # base-fusion tau (used only for the changed-anchor convention)
USE_CLS2 = True

# Calibration of the fused Fusion2 score (p-scale).  TAU is the official pooled-40 clean
# calibration run on the actual runtime val+train predictions (score.py calibrate,
# see reports/official_calibrate_v7_2.json): nextafter(runtime val_005 clean
# peak 0.199434605536604, inf).  It differs from the offline float64 Fusion2 tau
# (0.199434606942551) by 1.4e-9 due to float32 synthseq rounding; trigger sets and
# anchors are identical on all 50 val + 150 train + 80 holdout scans.
TAU = 0.19943460553660383
CAL = fusion2mod.load_calib()
TAU_V6 = float(CAL["tau_v6"])
TAU_FAST = float(CAL["tau_fast"])
TAU_REF = TAU_V6
W_FAST = TAU_REF / TAU_FAST
SIGMOID = lambda z: 1.0 / (1.0 + np.exp(-z))


def _concat_binary(ex_list):
    """Concatenate binary (single-output) exported HGB models into one 2-output FastHGB."""
    trees = []
    for k, ex in enumerate(ex_list):
        for t in ex["trees"]:
            t2 = dict(t)
            t2["out"] = k
            trees.append(t2)
    baseline = np.array([ex["baseline"].ravel()[0] for ex in ex_list], dtype=np.float32)
    return {"trees": trees, "baseline": baseline, "n_classes": 2, "is_regressor": False,
            "learning_rate": 1.0, "classes": np.array([0, 1], dtype=np.int64)}


_MODELS = {}


def _models():
    if _MODELS:
        return _MODELS
    _MODELS["det23"] = hf.FastHGB(_concat_binary([
        eg.load(str(HERE / "det_synth_v2_model.npz")),
        eg.load(str(HERE / "det_synth_v3_model.npz")),
    ]))
    _MODELS["rad1"] = hf.load_fast(str(HERE / "radius_v1_model.npz"))
    _MODELS["rad2"] = hf.load_fast(str(HERE / "radius_v2_model.npz"))
    _MODELS["det1"] = hf.FastHGB(eg.load(str(HERE / "det_synth_v1_model.npz")))
    _MODELS["v6synth"] = hf.FastHGB(eg.load(str(HERE / "classifier_v6_synth.npz")))
    return _MODELS


def _first_true(mask):
    h = np.flatnonzero(mask)
    return int(h[0]) if h.size else -1


def _run_conv(x, k):
    """True at y iff x[y-k+1..y] all true (k consecutive lines), like build_cls2_extra."""
    x = np.asarray(x, dtype=np.int32)
    if k <= 1:
        return x
    cs = np.cumsum(x)
    out = np.zeros_like(x)
    out[k - 1:] = (cs[k - 1:] - np.concatenate([[0], cs[:-k]])) == k
    return out


class Detector:
    def __init__(self, scan_info):
        si = dict(scan_info or {})
        self.pitch = float(si.get("pixel_size_nm", 1.0))
        self.r0 = float(si.get("nominal_R0_nm", R0_DEFAULT))
        self.alpha = float(si.get("nominal_alpha_deg", 15.0))
        self.n_lines = int(si.get("n_lines", 1024))
        self.n_columns = int(si.get("n_columns", 1024))
        self.feats = OnlineFeatures(self.pitch)
        self.lfeats = OnlineLevelFeatures()
        self.fs = fsmod.FastStep({"n_columns": self.n_columns, "pixel_size_nm": self.pitch},
                                 cfg={"variants": ("gate", "drop")})
        self.ab = FastAbrupt({"n_columns": self.n_columns}, k=2, cap=3.0, warmup=102)
        self.rrf = RawRowFeatures(self.pitch, self.n_columns)
        self.exp = ExpertRows(self.pitch, self.n_columns)
        self.seq = SynthSeqDetector({"pixel_size_nm": self.pitch, "n_lines": self.n_lines,
                                     "n_columns": self.n_columns})
        self.ghost = ghostmod.GhostExpert({"pixel_size_nm": self.pitch, "n_lines": self.n_lines,
                                           "n_columns": self.n_columns},
                                          model_dir=HERE, models=("ghost_model_synth0.npz",))
        self.fusion2 = fusion2mod.Fusion2(CAL)
        self.h_arrays = {nm: [] for nm in H_NAMES}
        self.trace = []
        self.retrace = []
        self.lr = []
        self.levels = []
        self.sigma = []
        self.sharp = []
        self.trdiff = []
        self.zstd = []
        self.pv6 = []
        self.pfast = []
        self.pdeg = []
        self.pseq = []
        self.seq_probs = []
        self.gsolo_raw = []
        self.p1 = []
        self.ystar_v6 = -1
        self.fs_raw = []
        self.fs_lpPg_z = []
        self.fs_lpNg_z = []
        self.fs_lpPd_z = []
        self.fs_lpPg_avg = []
        self.fs_lpNg_avg = []
        self.fs_lpPd_avg = []
        self.s_abrupt = []
        self.s_diff = []
        self.s_mass = []
        self.v_diff = []
        self.v_mass = []
        self.raw = np.zeros((self.n_lines, N_RAW), dtype=np.float64)
        self.ystar = -1
        self._last_probs = None
        self._models = _models()

    # ------------------------------------------------------------------ streaming
    def step(self, y, row_trace, row_retrace):
        if y != len(self.pdeg):
            raise ValueError("lines must arrive in order, starting at 0")
        tr = np.array(row_trace, dtype=np.float32)
        rt = np.array(row_retrace, dtype=np.float32)
        self.trace.append(tr)
        self.retrace.append(rt)

        # --- v6 feature pipeline (exact)
        lr, levels, sigma, _ = dc.lr_rich(tr, rt, self.pitch, dc.CONFIG)
        z, sig = dc.combine_channels(tr, rt)
        hp = z - gaussian_filter1d(z, 3.0)
        sharp = float(np.sqrt(np.mean(hp * hp)))
        trdiff = float(sig)
        zstd = float(np.std(z))
        self.lr.append(lr)
        self.levels.append(levels)
        self.sigma.append(sigma)
        self.sharp.append(sharp)
        self.trdiff.append(trdiff)
        self.zstd.append(zstd)
        x1 = self.feats.update(lr, sharp, trdiff, zstd)
        x2 = self.lfeats.update(levels, sigma)
        # v6 det-v1 probability p1 (for the v6 anchor used by x_v6_last_q features)
        if y < MIN_ONSET:
            p1 = 0.0
        else:
            raw1 = self._models["det1"].predict_raw_row(x1[0])
            p1 = float(SIGMOID(float(raw1[0])))
        self.p1.append(p1)
        if self.ystar_v6 < 0 and y >= MIN_ONSET and p1 >= TAU_ANCHOR_V6:
            self.ystar_v6 = y

        # --- faststep physics branch
        fo = self.fs.step(y, tr, rt)
        p_fast = float(fo["p"])
        self.fs_raw.append(float(fo["raw"]))
        self.fs_lpPg_z.append(float(fo["z_Z0_comb_lpPg"]))
        self.fs_lpNg_z.append(float(fo["z_Z0_comb_lpNg"]))
        self.fs_lpPd_z.append(float(fo["z_Z0_comb_lpPd"]))
        self.fs_lpPg_avg.append(float(fo["avg_Z1_comb_lpPg"]))
        self.fs_lpNg_avg.append(float(fo["avg_Z1_comb_lpNg"]))
        self.fs_lpPd_avg.append(float(fo["avg_Z1_comb_lpPd"]))

        # --- abrupt / raw row features
        ao = self.ab.step(y, tr, rt)
        self.s_abrupt.append(float(ao["s_abrupt"]))
        self.s_diff.append(float(ao["s_diff"]))
        self.s_mass.append(float(ao["s_mass"]))
        self.v_diff.append(float(ao["v_diff"]))
        self.v_mass.append(float(ao["v_mass"]))
        self.raw[y] = self.rrf.step(y, tr, rt)
        eo = self.exp.step(y, tr, rt)
        for nm in H_NAMES:
            self.h_arrays[nm].append(float(eo[nm]))

        # --- v6 probability
        if y < MIN_ONSET:
            p_v6 = 0.0
        else:
            X = np.concatenate([x1, x2], axis=1).astype(np.float32)
            raw2 = self._models["det23"].predict_raw_row(X[0])
            p2 = float(SIGMOID(float(raw2[0])))
            p3 = float(SIGMOID(float(raw2[1])))
            p_v6 = float(np.clip(max(p2, p3), 0.0, 1.0))
        self.pv6.append(p_v6)
        self.pfast.append(p_fast)

        # --- synthseq streaming branch (5-class MLP -> class probs at line y)
        p_seq, probs_seq = self.seq.step(y, tr, rt)
        self.pseq.append(float(p_seq))
        self.seq_probs.append(np.asarray(probs_seq, dtype=np.float64))

        # --- ghost_solo streaming branch (ghost_model_synth0 only)
        self.ghost.step(y, tr, rt)
        raw_gsolo = float(self.ghost.raw_y)
        self.gsolo_raw.append(raw_gsolo)

        # --- Fusion2 mapping (base OR synthseq OR ghost_solo), forced 0 below MIN_ONSET
        p_deg = self.fusion2.update(y, p_v6, p_fast, seq_probs=probs_seq,
                                    gsolo_raw=raw_gsolo)
        self.pdeg.append(p_deg)

        if self.ystar < 0 and y >= MIN_ONSET and p_deg >= TAU:
            self.ystar = y

        if y == self.n_lines - 1:
            probs = self._class_probs(p_deg)
            self._last_probs = probs
        else:
            probs = np.array([1.0 - p_deg, p_deg / 4.0, p_deg / 4.0, p_deg / 4.0, p_deg / 4.0])
        return p_deg, probs

    # ------------------------------------------------------------------ classifier
    def _feature_dict(self, n):
        return {
            "lr": np.asarray(self.lr, float),
            "levels": np.asarray(self.levels, float),
            "sigma": np.asarray(self.sigma, float),
            "sharp": np.asarray(self.sharp, float),
            "trdiff": np.asarray(self.trdiff, float),
            "zstd": np.asarray(self.zstd, float),
            "raw": self.raw[:n],
            "fs_p": np.asarray(self.pfast, float),
            "fs_raw": np.asarray(self.fs_raw, float),
            "fs_lpPg_z": np.asarray(self.fs_lpPg_z, float),
            "fs_lpNg_z": np.asarray(self.fs_lpNg_z, float),
            "fs_lpPd_z": np.asarray(self.fs_lpPd_z, float),
            "fs_lpPg_avg": np.asarray(self.fs_lpPg_avg, float),
            "fs_lpNg_avg": np.asarray(self.fs_lpNg_avg, float),
            "fs_lpPd_avg": np.asarray(self.fs_lpPd_avg, float),
            "h_arrays": {nm: np.asarray(v, float) for nm, v in self.h_arrays.items()},
            "s_abrupt": np.asarray(self.s_abrupt, float),
            "s_diff": np.asarray(self.s_diff, float),
            "s_mass": np.asarray(self.s_mass, float),
            "v_diff": np.asarray(self.v_diff, float),
            "v_mass": np.asarray(self.v_mass, float),
            "pv6": np.asarray(self.pv6, float),
            "pfused": np.asarray(self.pdeg, float),
        }

    def _v6_last_class_q(self, dv6):
        """v6 detector's 4-class probs q at its own anchor (for x_v6_last_q_*)."""
        n = len(self.pdeg)
        if self.ystar_v6 >= 0:
            jv = int(self.ystar_v6)
        else:
            seg = np.asarray(self.p1[MIN_ONSET:], float)
            seg = np.where(np.isfinite(seg), seg, -1.0)
            jv = MIN_ONSET + (int(np.argmax(seg)) if len(seg) else 0)
        jv = cf.clamp_anchor(jv, n)
        f = cf.v6_cls_features(dv6, jv, self.pitch)
        X = np.array([f.get(k, np.nan) for k in cf.V6_CLS_NAMES], dtype=np.float64)
        return v6clsmod.model().predict_proba(X)[0]

    def _seq_raw_array(self, n):
        sp = np.asarray(self.seq_probs[:n], dtype=np.float64)
        pc = np.maximum(sp[:, 0], 1e-300)
        pd = np.maximum(sp[:, 1:].sum(axis=1), 1e-300)
        raw = np.log(pd / pc)
        raw[:MIN_ONSET] = -20.0
        return raw

    def _class_probs(self, p_last):
        if not USE_CLS2:
            return self._class_probs_v1(p_last)
        cls2mod._get()  # populate FEATURE_NAMES / V6_FEATURE_NAMES
        n = len(self.pdeg)
        d = self._feature_dict(n)
        j_raw, j, triggered = fusion2mod.anchor_of(np.asarray(self.pdeg, np.float64), TAU)
        j = int(j)
        meta = {"pitch": self.pitch, "untriggered": not bool(triggered),
                "tau_v6": TAU_V6, "tau_fast": TAU_FAST, "w_fast": W_FAST,
                "raw_names": RAW_SIGNAL_NAMES}
        names, vals = cf.extract(d, j, self.pitch, meta)
        fmap = {k: v for k, v in zip(names, vals)}
        dv6 = {"lr": d["lr"], "levels": d["levels"], "sigma": d["sigma"],
               "sharp": d["sharp"], "trdiff": d["trdiff"], "zstd": d["zstd"]}
        pv6 = np.asarray(self.pv6, dtype=np.float64)[:n]
        pfast = np.asarray(self.pfast, dtype=np.float64)[:n]
        # 63 v6 anchor features at fusion2 anchor -> frozen v6-synth classifier (x_q6_*).
        # Convention of the frozen classifier2 training: scans whose fusion2 anchor/triggered
        # equal the base-fusion anchor/triggered use the cached interleaved v6 feature order
        # (classifier_features.V6_CLS_NAMES); scans whose anchor/trigger changed use the
        # grouped order (classifier2_model.v6_names).  Reproduces offline q6 exactly.
        p_base = np.clip(np.maximum(pv6, W_FAST * pfast), 0.0, 1.0)
        p_base[:MIN_ONSET] = 0.0
        bh = np.flatnonzero(p_base[MIN_ONSET:] >= TAU_BASE)
        if bh.size:
            jb_raw = int(bh[0]) + MIN_ONSET; tb = True
        else:
            jb_raw = int(np.argmax(p_base[MIN_ONSET:])) + MIN_ONSET; tb = False
        jb = fusion2mod.clamp_anchor(jb_raw, n)
        changed = bool((j != jb) or (bool(triggered) != tb))
        f6 = cf.v6_cls_features(dv6, j, self.pitch)
        if changed:
            X6 = np.array([f6.get(k, np.nan) for k in cls2mod.V6_FEATURE_NAMES], dtype=np.float64)
        else:
            X6 = np.array([f6.get(k, np.nan) for k in cf.V6_CLS_NAMES], dtype=np.float64)
        q6 = self._models["v6synth"].predict_proba(X6[None, :])[0]
        # v6 detector's own last-line class probs (x_v6_last_q_*)
        q_v6_last = self._v6_last_class_q(dv6)
        pv6_last = float(self.pv6[-1])
        # 46 classifier-v2 extras (exact formulas of fusion2/build_cls2_extra.py)
        tau_E = float(CAL["tau_E"]); q_seq = float(CAL["q_seq"]); k_seq = int(CAL["k_seq"])
        q_gs = float(CAL["q_gsolo"]); b0 = float(CAL["b0_gsolo"])
        seq_raw = self._seq_raw_array(n)
        gs_raw = np.asarray(self.gsolo_raw, dtype=np.float64)[:n]
        e_base = np.maximum(pv6 / TAU_V6, pfast / TAU_FAST)
        base_cm = np.maximum.accumulate(e_base)
        run_seq = _run_conv(seq_raw >= q_seq, k_seq)
        e_seq = np.where(run_seq, tau_E + (seq_raw - q_seq), 0.0)
        g_gate = (gs_raw >= q_gs) & (base_cm >= b0)
        e_gs = np.where(g_gate, tau_E + (gs_raw - q_gs), 0.0)
        E = np.maximum(np.maximum(e_base, e_seq), e_gs)
        seq_first = _first_true(run_seq)
        gs_first = _first_true(g_gate)
        sp = np.asarray(self.seq_probs[:n], dtype=np.float64)
        extras = {
            "x_anchor_raw_frac": j_raw / 1024.0,
            "x_anchor_clamped": float(j),
            "x_trig": float(triggered),
            "x_e_base_j": float(e_base[j]),
            "x_e_base_cm_j": float(base_cm[j]),
            "x_e_base_max": float(e_base.max()),
            "x_e_seq_j": float(e_seq[j]),
            "x_e_gs_j": float(e_gs[j]),
            "x_E_j": float(E[j]),
            "x_a_base": float(e_base[j] >= tau_E),
            "x_a_seq": float(e_seq[j] >= tau_E),
            "x_a_gs": float(e_gs[j] >= tau_E),
            "x_seq_raw_j": float(seq_raw[j]),
            "x_seq_raw_last": float(seq_raw[-1]),
            "x_seq_raw_max": float(seq_raw.max()),
            "x_seq_raw_argmax_frac": float(seq_raw.argmax()) / 1024.0,
            "x_seq_trig": float(seq_first >= 0),
            "x_seq_run_first_frac": (seq_first if seq_first >= 0 else 1024) / 1024.0,
            "x_seq_first_minus_anchor": (j - seq_first if seq_first >= 0 else 0) / 1024.0,
            "x_seq_trig_before_anchor": float(seq_first >= 0 and seq_first <= j),
            "x_seq_run_count_frac": float(run_seq.sum()) / 1024.0,
            "x_gs_raw_j": float(gs_raw[j]),
            "x_gs_raw_max": float(gs_raw.max()),
            "x_gs_raw_argmax_frac": float(gs_raw.argmax()) / 1024.0,
            "x_gs_trig": float(gs_first >= 0),
            "x_gs_first_frac": (gs_first if gs_first >= 0 else 1024) / 1024.0,
            "x_gs_first_minus_anchor": (j - gs_first if gs_first >= 0 else 0) / 1024.0,
            "x_gs_trig_before_anchor": float(gs_first >= 0 and gs_first <= j),
            "x_gs_count_frac": float(g_gate.sum()) / 1024.0,
            "x_base_trig_before_anchor": float(np.maximum.accumulate(e_base >= tau_E)[j]),
        }
        for k in range(1, 5):
            extras[f"x_seq_q_last_{k}"] = float(sp[-1, k])
            extras[f"x_seq_q_anchor_{k}"] = float(sp[j, k])
            extras[f"x_v6_last_q_{k}"] = float(pv6_last * q_v6_last[k - 1])
            extras[f"x_q6_{k}"] = float(q6[k - 1])
        fmap.update(extras)
        names_out = list(cls2mod.FEATURE_NAMES)
        missing = [k for k in names_out if k not in fmap]
        if missing:
            raise KeyError(f"classifier2 features missing: {missing[:5]}")
        X = np.array([fmap[k] for k in names_out], dtype=np.float64)
        self._cls_dbg = dict(j_raw=int(j_raw), anchor=int(j), triggered=bool(triggered),
                             changed=changed, X=X, X6=X6)
        return cls2mod.predict_class_probs(X, float(p_last), v6_features=X6)

    def _class_probs_v1(self, p_last):
        """Previous classifier v1 (kept as fallback; USE_CLS2 toggles)."""
        n = len(self.pdeg)
        d = self._feature_dict(n)
        j_raw, j, triggered = fusion2mod.anchor_of(np.asarray(self.pdeg, np.float64), TAU)
        j = int(j)
        if not triggered:
            j = cf.clamp_anchor(j, n)
        meta = {"pitch": self.pitch, "untriggered": not bool(triggered),
                "tau_v6": TAU_V6, "tau_fast": TAU_FAST, "w_fast": W_FAST,
                "raw_names": RAW_SIGNAL_NAMES}
        names, vals = cf.extract(d, j, self.pitch, meta)
        fmap = {k: v for k, v in zip(names, vals)}
        X = np.array([fmap.get(k, np.nan) for k in clsmod.FEATURE_NAMES], dtype=np.float64)
        dv6 = {"lr": d["lr"], "levels": d["levels"], "sigma": d["sigma"],
               "sharp": d["sharp"], "trdiff": d["trdiff"], "zstd": d["zstd"]}
        f6 = cf.v6_cls_features(dv6, j, self.pitch)
        X6 = np.array([f6.get(k, np.nan) for k in cf.V6_CLS_NAMES], dtype=np.float64)
        return clsmod.predict_class_probs(X, float(p_last), v6_features=X6)

    # ------------------------------------------------------------------ finalize
    def radius_per_line(self):
        n = len(self.pdeg)
        lr = np.asarray(self.lr, float)
        sharp = np.asarray(self.sharp, float)
        zstd = np.asarray(self.zstd, float)
        X, _ = _radius_features(lr, sharp, zstd, self.pitch)
        m1, m2 = self._models["rad1"], self._models["rad2"]
        r1 = m1.predict(X)
        r2 = m2.predict(X)
        rad = 0.5 * (r1 + r2)
        rad = np.where(np.isfinite(rad), rad, self.r0)
        return np.maximum(rad, self.r0)[:n]

    def finalize(self):
        n = len(self.pdeg)
        P_raw = self.radius_per_line()
        R7, sh = recon.radius_from_curve(P_raw)
        probs = self._last_probs
        if probs is None:
            probs = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        surface, _ = recon.reconstruct_surface(
            np.array(self.trace), np.array(self.retrace), R7, sh, self.pitch,
            class_probs=probs, P_raw_ref=P_raw)
        return {"tip_radius_per_line": R7[:n].astype(np.float32),
                "surface": surface.astype(np.float32)}


def _radius_features(lr, sharp, zstd, pitch):
    import radius_features as rf
    return rf.radius_features_numpy(lr, sharp, zstd, pitch)
