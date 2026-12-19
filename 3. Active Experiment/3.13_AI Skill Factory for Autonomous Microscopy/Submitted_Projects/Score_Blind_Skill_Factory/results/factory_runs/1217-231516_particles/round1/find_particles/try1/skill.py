"""find_particles: 低倍率の1枚撮りで粒子を探し、像の向きをステージ移動の像ずれから測って座標に直す。

使っている物理:
- 粒子は不透明に近い塊で、明視野像では暗い点になる（質量厚さコントラスト）。ビームが C2 の交差点にあると
  視野の一部しか照らさない。交差点の両側では強度の逆二乗で暗くなりながら全面を照らすので、
  「全面が一様に照らされる中で最も明るい」C2 強度を像の四隅/中央比で探す。
- 最低倍率では視野が 6 µm 角（開始位置 ±3 µm）より広く、ステージを動かさずに1枚で全域を撮れる。
  ステージ移動は倍率も向きも指示どおりにならないので、使うのは像の向きの校正だけにする。
- 像の向き: ステージを x, y に少し動かし、動かす前後の像を相互相関で重ねて、像の行・列方向に対する
  試料 x, y の向きを測る（回転と行列式の符号）。長さは画素サイズ（メタデータ）で与える。
- 検出: 背景（照明むら）を引き、平滑化して暗い塊を閾値（ロバストな雑音の 3.5 倍）で切り、面積から
  等価直径、慣性主軸の比から縦横比を出して、渡された範囲に合うものだけを返す。
手順: 倍率を最低に → C2 強度を探す → 開始位置で1枚撮る → x, y に動かして2枚撮り向きを測る
→ 検出して試料座標（開始位置の読み値 + 像の変位）に変換して返す。
"""
import math
import time

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.registration import phase_cross_correlation
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "find_particles", "task": "find_particles", "instrument": "TEM",
         "description": "Find particles of a given size / aspect ratio within 3 um of the start by one low-magnification "
                        "frame; image orientation is calibrated from two small stage moves.",
         "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max]"}}

N_MAIN, T_MAIN = 2048, 1.0


def _snap(m, n, t):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _flood(d):
    n = d.shape[0]
    k = max(n // 8, 2)
    c = d[n // 2 - k:n // 2 + k, n // 2 - k:n // 2 + k].mean()
    e = [d[:k, :k].mean(), d[:k, -k:].mean(), d[-k:, :k].mean(), d[-k:, -k:].mean()]
    return min(e) / max(c, 1e-9), c


def _scan(m, vals):
    rec = []
    for v in vals:
        m.optics.intensity = float(v)
        d, _ = _snap(m, 64, 0.05)
        r, c = _flood(d)
        rec.append((float(v), r, c))
    return rec


def _set_flood(m):
    """全面が一様に照らされる C2 強度のうち、最も明るい（交差点に近い）ものにする。"""
    rec = _scan(m, np.linspace(0.02, 0.98, 25))
    ok = [x for x in rec if x[1] >= 0.93]
    if not ok:
        best = max(rec, key=lambda x: x[1])
        m.optics.intensity = best[0]
        return {"flood": False, "I": best[0]}
    best = max(ok, key=lambda x: x[2])
    fine = _scan(m, np.arange(best[0] - 0.04, best[0] + 0.041, 0.005).clip(0.0, 1.0))
    fok = [x for x in fine if x[1] >= 0.95]
    b = max(fok, key=lambda x: x[2]) if fok else best
    # 交差点側の隣が全面を照らせていないなら、反対側へ少し退いて余裕を取る
    side = [x[0] for x in fine if x[1] < 0.95]
    shift = 0.0
    if side:
        shift = 0.015 if np.mean(side) < b[0] else -0.015
    v = float(np.clip(b[0] + shift, 0.0, 1.0))
    m.optics.intensity = v
    return {"flood": True, "I": v}


def _prep(d):
    h = ndi.gaussian_filter(d, 1.5) - ndi.gaussian_filter(d, 25)
    n = h.shape[0]
    w = np.hanning(n)
    return h * np.outer(w, w)


def _shift(a, b):
    """a の中の特徴が b の中でどれだけ動いたか（a 上の位置 - b 上の位置、画素、(行, 列)）。"""
    s, _, _ = phase_cross_correlation(_prep(a), _prep(b), upsample_factor=10, normalization=None)
    return np.asarray(s, float)


def _axes(sx, sy):
    """ステージ +x, +y の像上の方向 (行, 列) から、直交基底 e1, e2 を作る。"""
    ux = sx / max(np.linalg.norm(sx), 1e-9)
    uy = sy / max(np.linalg.norm(sy), 1e-9)
    h = 1.0 if (ux[0] * uy[1] - ux[1] * uy[0]) >= 0 else -1.0
    rot = lambda v: np.array([-v[1], v[0]])        # +90 度
    rin = lambda v: np.array([v[1], -v[0]])        # -90 度
    e1 = ux + (rin(uy) if h > 0 else -rin(uy))
    e1 = e1 / max(np.linalg.norm(e1), 1e-9)
    e2 = h * rot(e1)
    return e1, e2, h


def _detect(d, px, lo, hi, alo, ahi):
    h = d - ndi.gaussian_filter(d, 40)
    s = ndi.gaussian_filter(h, 1.5)
    sd = 1.4826 * np.median(np.abs(s - np.median(s)))
    mask = ndi.binary_opening(s < -3.5 * sd)
    lab = measure.label(mask)
    amin = max(6.0, 0.35 * math.pi / 4 * (0.8 * lo / px) ** 2)
    out = []
    for r in measure.regionprops(lab):
        if r.area < amin:
            continue
        dq = 1.08 * math.sqrt(4 * r.area / math.pi) * px
        ar = r.axis_major_length / max(r.axis_minor_length, 1e-6)
        if lo * 0.9 <= dq <= hi * 1.1 and alo * 0.8 <= ar <= ahi * 1.2:
            out.append((r.centroid[0], r.centroid[1], dq, ar))
    return out


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **params):
    m = microscope
    out = {"positions_nm": []}
    dbg = {}
    lo, hi = float(size_nm[0]), float(size_nm[1])
    alo, ahi = float(aspect[0]), float(aspect[1])
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
        dbg["mag"] = float(m.optics.magnification.value.nominal)
        dbg["flood"] = _set_flood(m)
        d0, px = _snap(m, N_MAIN, T_MAIN)
        p0 = m.specimen.stage.position
        x0, y0 = p0.x * 1e9, p0.y * 1e9
        dbg.update(px=round(px, 3), start_nm=[round(x0, 1), round(y0, 1)], mean=round(float(d0.mean()), 1))
        cand = _detect(d0, px, lo, hi, alo, ahi)
        dbg["n_cand"] = len(cand)
        n = d0.shape[0]
        cen = (n - 1) / 2.0
        # 暫定の向き（校正に失敗したとき用。行が試料 x、列が試料 y）
        e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        dbg["calibrated"] = False
        try:
            step = 0.12 * n * px
            shifts = []
            for dx, dy in ((step, 0.0), (0.0, step)):
                m.specimen.stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
                time.sleep(0.3)
                d1, _ = _snap(m, N_MAIN, T_MAIN)
                shifts.append(_shift(d0, d1))
            sx, sy = shifts
            lx, ly = np.linalg.norm(sx) * px, np.linalg.norm(sy) * px
            dbg["shift_px"] = [np.round(sx, 1).tolist(), np.round(sy, 1).tolist()]
            cosang = abs(np.dot(sx, sy)) / max(np.linalg.norm(sx) * np.linalg.norm(sy), 1e-9)
            if 0.3 * step <= lx <= 1.3 * step and 0.3 * step <= ly <= 1.3 * step and cosang < 0.3:
                e1, e2, h = _axes(sx, sy)
                dbg["calibrated"] = True
                dbg["handed"] = h
                dbg["theta_deg"] = round(math.degrees(math.atan2(e1[1], e1[0])), 2)
        except Exception as ex:
            dbg["cal_error"] = repr(ex)[:120]
        pos = []
        for r, c, dq, ar in cand:
            p = np.array([r - cen, c - cen])
            X, Y = px * float(e1 @ p), px * float(e2 @ p)
            pos.append([round(x0 + X, 1), round(y0 + Y, 1)])
        out["positions_nm"] = pos
    except Exception as ex:
        dbg["error"] = repr(ex)[:200]
    out["debug"] = dbg
    return out
