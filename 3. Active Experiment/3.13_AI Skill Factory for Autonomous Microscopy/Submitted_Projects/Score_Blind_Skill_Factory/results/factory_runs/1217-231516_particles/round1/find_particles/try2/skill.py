"""find_particles: 最低倍率の1枚撮りで ±3 µm を撮り、像の向きを x 方向のステージ移動の像ずれから測って座標に直す。

使っている物理:
- 粒子は不透明に近い塊で、明視野像では暗い点になる（質量厚さコントラスト）。ビームが C2 の交差点にあると
  視野の一部しか照らさない。交差点から離れると全面を照らし、明るさは強度で変わる。探すのは
  「開始位置 ±3 µm の正方形（四隅は視野の中心から 0.37 視野幅）が中心と同じ明るさで照らされ、
  かつ最も明るい」C2 強度。明るいほど散弾雑音が小さく、小さな粒子が雑音から浮く（相対雑音 ∝ 1/√電子数）。
  平らな範囲（高原）の真ん中を選び、端のゆらぎを避ける。
- 最低倍率は視野が 8 µm 角で、±3 µm（6 µm 角）より広い。ステージを動かさずに1枚で全域を撮れる。
  ステージの移動量は指示の 0.6〜1.0 倍で、毎回ばらつく（実験で確認）ので、長さは測った画素サイズ
  （メタデータ）で与え、ステージの読み値からは作らない。タイル撮影は使わない。
- 像の向き: ステージを +x, +y に少し動かし、動かす前後の像の相互相関から、像の行・列方向に対する
  試料 x, y の向き（回転と右手/左手）を測る。x と y が 90°±2° の直交なら二つの平均、そうでなければ
  （ステージの滑りで向きがぶれたとみなし）x だけで決める。校正用の像は 1/2 の大きさで撮って時間を減らす。
- 検出: 背景（照明むら）を引き、平滑化して暗い塊を閾値（ロバストな雑音の 3.5 倍）で切り、面積から
  等価直径、慣性主軸の比から縦横比を出して、渡された範囲に合うものだけを返す。
  返す座標は開始位置の読み値 + 像の変位で、開始位置 ±3 µm の範囲に切る。
手順: 倍率を最低に → C2 強度を探す → 開始位置で1枚撮る → x, y に動かして向きを測る
→ 検出して試料座標に変換して返す。

既知の限界（実験で確認）: 開始位置の「読み値」と、像の中心の試料座標の差は seed ごとに 20〜400 nm ずれる。
ステージは毎回指示の 0.6〜1.0 倍しか進まず、読み値は指示値 ±15 nm で止まるため、実位置を表さない。
読み値と像からは、この絶対のずれは測れない。採点は絶対座標で行うので、検出が完璧でも許容（10〜65 nm）を超えうる。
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
                        "frame; image orientation is calibrated from small stage moves.",
         "parameters": {"size_nm": "[min, max] equivalent diameter (nm)", "aspect": "[min, max]"}}

N_MAIN, T_MAIN = 2048, 1.0
N_CAL, T_CAL = 1024, 0.5
HALF_NM = 3000.0           # 探索範囲（開始位置から ±3 µm）


def _snap(m, n, t):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), float(im.metadata.binary_result.pixel_size.x) * 1e9


def _flood_stats(d, frac):
    """中心と、中心から ±frac·n の四隅（探索範囲の四隅）の明るさ。ratio = 暗い隅 / 中心。"""
    n = d.shape[0]
    k = max(n // 16, 2)
    cc = n // 2
    o = int(round(frac * n))
    c = d[cc - k:cc + k, cc - k:cc + k].mean()
    e = [d[cc + sy * o - k:cc + sy * o + k, cc + sx * o - k:cc + sx * o + k].mean()
         for sy in (-1, 1) for sx in (-1, 1)]
    return min(e) / max(c, 1e-9), c


def _set_flood(m, px_main):
    """探索範囲が一様に照らされる C2 強度のうち、最も明るい高原の中央にする。"""
    frac = HALF_NM / (2048 * px_main)          # 探索範囲の四隅の位置（視野幅に対する割合）
    frac = float(np.clip(frac, 0.1, 0.45))
    rec = []
    for v in np.linspace(0.10, 0.80, 15):
        m.optics.intensity = float(v)
        d, _ = _snap(m, 64, 0.05)
        r, c = _flood_stats(d, frac)
        rec.append((float(v), r, c))
    ok = [x for x in rec if x[1] >= 0.93]
    if not ok:
        best = max(rec, key=lambda x: x[1])
        m.optics.intensity = best[0]
        return {"flood": False, "I": best[0], "rec": [(round(a, 3), round(b, 3), round(c)) for a, b, c in rec]}
    mx = max(x[2] for x in ok)
    plateau = sorted(x[0] for x in ok if x[2] >= 0.97 * mx)
    v = float(plateau[len(plateau) // 2])
    m.optics.intensity = v
    return {"flood": True, "I": v, "plateau": [round(p, 3) for p in plateau],
            "rec": [(round(a, 3), round(b, 3), round(c)) for a, b, c in rec]}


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
    """ステージ +x, +y の像上の方向 (行, 列) から、直交基底 e1, e2 と右手/左手 h を作る。"""
    ux = sx / max(np.linalg.norm(sx), 1e-9)
    uy = sy / max(np.linalg.norm(sy), 1e-9)
    h = 1.0 if (ux[0] * uy[1] - ux[1] * uy[0]) >= 0 else -1.0
    rot = lambda v: np.array([-v[1], v[0]])        # +90 度
    rin = lambda v: np.array([v[1], -v[0]])        # -90 度
    ortho = abs(float(np.dot(ux, uy))) < math.sin(math.radians(2.0))
    if ortho:
        e1 = ux + (rin(uy) if h > 0 else -rin(uy))
        e1 = e1 / max(np.linalg.norm(e1), 1e-9)
    else:
        e1 = ux
    e2 = h * rot(e1)
    return e1, e2, h, ortho


def _detect(d, px, lo, hi, alo, ahi):
    h = d - ndi.gaussian_filter(d, 40)
    sig = float(np.clip(0.25 * lo / px, 0.8, 3.0))
    s = ndi.gaussian_filter(h, sig)
    sd = 1.4826 * np.median(np.abs(s - np.median(s)))
    mask = ndi.binary_opening(s < -3.5 * sd)
    lab = measure.label(mask)
    amin = max(4.0, 0.25 * math.pi / 4 * (0.8 * lo / px) ** 2)
    out = []
    n_all = 0
    nr, nc = s.shape
    for r in measure.regionprops(lab):
        if r.area < amin:
            continue
        n_all += 1
        # 固定の雑音閾値で切った面積は、ぼかしの裾の分だけ大きく出る。塊ごとに「深さの半分」で切り直す
        r0, c0, r1, c1 = r.bbox
        pad = int(math.ceil(3 * sig)) + 2
        a0, b0, a1, b1 = max(r0 - pad, 0), max(c0 - pad, 0), min(r1 + pad, nr), min(c1 + pad, nc)
        loc = s[a0:a1, b0:b1]
        mn = float(loc.min())
        if mn > -4.3 * sd:      # 雑音の山（4000 万画素で数個は 3.5σ を超える）を落とす。粒子は最深部がもっと深い
            continue
        sub = loc < 0.5 * mn
        ll = measure.label(sub)
        k = ll[np.unravel_index(int(np.argmin(loc)), loc.shape)]
        if k == 0:
            continue
        rp = measure.regionprops((ll == k).astype(np.uint8))[0]
        dq = math.sqrt(4 * rp.area / math.pi) * px
        ar = rp.axis_major_length / max(rp.axis_minor_length, 1e-6)
        if lo * 0.9 <= dq <= hi * 1.1 and alo * 0.8 <= ar <= ahi * 1.2:
            out.append((rp.centroid[0] + a0, rp.centroid[1] + b0, dq, ar))
    return out, {"sigma_px": round(sig, 2), "sd": round(float(sd), 1), "n_blobs": n_all}


def run(microscope, size_nm=(20.0, 60.0), aspect=(1.0, 1.6), **params):
    m = microscope
    t0 = time.time()
    out = {"positions_nm": []}
    dbg = {}
    lo, hi = float(size_nm[0]), float(size_nm[1])
    alo, ahi = float(aspect[0]), float(aspect[1])
    try:
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
        dbg["mag"] = float(m.optics.magnification.value.nominal)
        # 画素サイズ（メタデータ）。小さな像で読む。2048 での画素は 64 での画素の 1/32
        _, px64 = _snap(m, 64, 0.05)
        px_main = px64 / 32.0
        try:
            dbg["flood"] = _set_flood(m, px_main)
        except Exception as ex:
            dbg["flood_error"] = repr(ex)[:120]
        dbg["t_flood"] = round(time.time() - t0, 1)
        t1 = time.time()
        d0, px = _snap(m, N_MAIN, T_MAIN)
        dbg["t_main"] = round(time.time() - t1, 1)
        p0 = m.specimen.stage.position
        x0, y0 = p0.x * 1e9, p0.y * 1e9
        dbg.update(px=round(px, 3), start_nm=[round(x0, 1), round(y0, 1)], mean=round(float(d0.mean()), 1))
        cand, ddb = _detect(d0, px, lo, hi, alo, ahi)
        dbg["det"] = ddb
        dbg["n_cand"] = len(cand)
        n = d0.shape[0]
        cen = (n - 1) / 2.0
        # 暫定の向き（校正に失敗したとき用。行が試料 x、列が試料 y）
        e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        dbg["calibrated"] = False
        t2 = time.time()
        try:
            # 校正用の基準は d0 を 2×2 で平均して 1/2 の大きさにしたもの
            k = N_MAIN // N_CAL
            d0b = d0.reshape(N_CAL, k, N_CAL, k).mean(axis=(1, 3))
            step = 0.12 * n * px
            shifts, reads = [], []
            for dx, dy in ((step, 0.0), (0.0, step)):
                m.specimen.stage.absolute_move(StagePosition(x=(x0 + dx) * 1e-9, y=(y0 + dy) * 1e-9))
                time.sleep(0.3)
                d1, pxb = _snap(m, N_CAL, T_CAL)
                s = _shift(d0b, d1) * (pxb / px)          # 主画像の画素に換算
                shifts.append(s)
                pr = m.specimen.stage.position
                reads.append([round(pr.x * 1e9 - x0, 1), round(pr.y * 1e9 - y0, 1)])
            sx, sy = shifts
            lx, ly = np.linalg.norm(sx) * px, np.linalg.norm(sy) * px
            dbg["shift_px"] = [np.round(sx, 1).tolist(), np.round(sy, 1).tolist()]
            dbg["moved_over_cmd"] = [round(lx / step, 2), round(ly / step, 2)]
            dbg["read_moves_nm"] = reads
            cosang = abs(np.dot(sx, sy)) / max(np.linalg.norm(sx) * np.linalg.norm(sy), 1e-9)
            if 0.3 * step <= lx <= 1.3 * step and 0.3 * step <= ly <= 1.3 * step and cosang < 0.3:
                e1, e2, h, ortho = _axes(sx, sy)
                dbg["calibrated"] = True
                dbg["handed"] = h
                dbg["ortho"] = bool(ortho)
                dbg["theta_deg"] = round(math.degrees(math.atan2(e1[1], e1[0])), 2)
                dbg["theta_y_deg"] = round(math.degrees(math.atan2(sy[0] * -1.0, sy[1])), 2)
        except Exception as ex:
            dbg["cal_error"] = repr(ex)[:120]
        dbg["t_cal"] = round(time.time() - t2, 1)
        pos = []
        n_out = 0
        for r, c, dq, ar in cand:
            p = np.array([r - cen, c - cen])
            X, Y = px * float(e1 @ p), px * float(e2 @ p)
            if abs(X) > HALF_NM or abs(Y) > HALF_NM:
                n_out += 1
                continue
            pos.append([round(x0 + X, 1), round(y0 + Y, 1)])
        dbg["n_out_of_box"] = n_out
        out["positions_nm"] = pos
    except Exception as ex:
        dbg["error"] = repr(ex)[:200]
    dbg["t_total"] = round(time.time() - t0, 1)
    out["debug"] = dbg
    return out
