# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""ADAPT candidate: test-time domain adaptation (new root, challenge 3.19).

Base: per-pixel classifier of B (claude_code_r2.py: rank features + random forest).
Modes (environment variable MODE), each one = a node of PREREGISTRO.md:
  base  ... B unchanged (internal control)
  fda   ... N1: Fourier style (FDA) of the training images towards the test image
  ens   ... N2: 3 normalizations with voting
  hist  ... N3: histogram matching training -> test
  st    ... N4: self-training with pseudo-labels from the test image
  coral ... N5: CORAL (alignment of feature covariances)
  fda_st / hist_st ... N6: composition of style + self-training
  memo  ... N7: best node + mean over augmentations and risk = disagreement (base in MEMO_BASE)

No leakage: fit() only uses `entrenamiento`; decidir() only uses replay.request("bse_low")
and the test image itself (allowed by the assignment). Nothing depends on the specimen name.
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from sklearn.ensemble import RandomForestClassifier

MODE = os.environ.get("MODE", "base")
MEMO_BASE = os.environ.get("MEMO_BASE", "fda")
BETA_FDA = float(os.environ.get("BETA_FDA", "0.05"))
P_HI = float(os.environ.get("P_HI", "0.9"))
P_LO = float(os.environ.get("P_LO", "0.1"))
SEMILLA = int(os.environ.get("SEED", "12345"))
VISTA = "bse_low"
BINS_RANGO = 256
PIXELES_POR_IMAGEN = 8000
SUBMUESTRA_PREDICCION = 100000
N_ESTIMADORES, MAX_DEPTH, MIN_SAMPLES_LEAF = 120, 16, 30
ADAPT_TREES, ADAPT_DEPTH, ADAPT_LEAF = 60, 12, 30


def _rango01(ch):
    h, edges = np.histogram(ch, bins=BINS_RANGO)
    cdf = np.cumsum(h).astype(np.float64)
    cdf /= max(cdf[-1], 1.0)
    idx = np.clip(np.searchsorted(edges, ch, side="right") - 1, 0, BINS_RANGO - 1)
    return cdf[idx].astype(np.float32)


def _var_local(a, s):
    m, m2 = gaussian_filter(a, s), gaussian_filter(a * a, s)
    return np.maximum(m2 - m * m, 0.0) ** 0.5


def _rasgos(a):
    fs = [a] + [gaussian_filter(a, s) for s in (1.0, 2.0, 4.0, 8.0)]
    for s in (1.0, 3.0):
        gy, gx = np.gradient(gaussian_filter(a, s))
        fs.append(np.hypot(gx, gy))
    fs += [gaussian_filter(a, 2.0, order=o) for o in ((2, 0), (1, 1), (0, 2))]
    fs += [a - gaussian_filter(a, 1.0), _var_local(a, 2.0), _var_local(a, 4.0),
           maximum_filter(a, size=5) - minimum_filter(a, size=5)]
    return np.stack([_rango01(c) for c in fs], axis=-1)


def _norm_pct(img):
    a = np.asarray(img, dtype=np.float64)
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)


def _norm_local(img):
    a = _norm_pct(img)
    bg = gaussian_filter(a, 8.0)
    return a / (bg + 0.05)


def _norm_hp(img):
    a = _norm_pct(img)
    return a - gaussian_filter(a, 4.0)


def _rasgos_norm(img, cual):
    if cual == "local":
        return _rasgos(_norm_local(img))
    if cual == "hp":
        return _rasgos(_norm_hp(img))
    return _rasgos(_norm_pct(img))


def _fase_phi(a):
    """Phase coordinate: (I - mu_dark)/(mu_bright - mu_dark) with a 2-component GMM."""
    from sklearn.mixture import GaussianMixture
    v = a.reshape(-1, 1)
    if v.shape[0] > 50000:
        idx = np.random.default_rng(0).choice(v.shape[0], size=50000, replace=False)
        s = v[idx]
    else:
        s = v
    try:
        g = GaussianMixture(2, covariance_type="full", random_state=0, max_iter=200).fit(s)
        mus = g.means_.ravel()
        mu_c, mu_m = float(np.min(mus)), float(np.max(mus))
    except Exception:
        mu_c, mu_m = float(np.percentile(a, 25)), float(np.percentile(a, 90))
    if mu_m - mu_c < 0.05:
        return np.full_like(a, 0.5, dtype=np.float32)
    phi = (a - mu_c) / (mu_m - mu_c)
    return np.clip(phi, -0.5, 1.5).astype(np.float32)


def _fase_phi3(a):
    """3 phases (groove/carbide/matrix): anchors = darkest and brightest main components."""
    from sklearn.mixture import GaussianMixture
    v = a.reshape(-1, 1)
    if v.shape[0] > 50000:
        idx = np.random.default_rng(0).choice(v.shape[0], size=50000, replace=False)
        s = v[idx]
    else:
        s = v
    try:
        g = GaussianMixture(3, covariance_type="full", random_state=0, max_iter=300).fit(s)
        mus = g.means_.ravel()
        ws = g.weights_.ravel()
        keep = [(m, w) for m, w in zip(mus, ws) if w >= 0.10]
        if len(keep) >= 2:
            ms = sorted(m for m, _ in keep)
            mu_c, mu_m = float(ms[0]), float(ms[-1])
        else:
            mu_c, mu_m = float(np.percentile(a, 25)), float(np.percentile(a, 75))
    except Exception:
        mu_c, mu_m = float(np.percentile(a, 25)), float(np.percentile(a, 75))
    if mu_m - mu_c < 0.05:
        return np.full_like(a, 0.5, dtype=np.float32)
    phi = (a - mu_c) / (mu_m - mu_c)
    return np.clip(phi, -0.5, 1.5).astype(np.float32)


def _rasgos_fase(img):
    """14 rank features + the raw phase coordinate (same physical scale in every image)."""
    a = _norm_pct(img)
    base = _rasgos(a)
    phi = _fase_phi(a)[..., None]
    return np.concatenate([base, phi], axis=-1)


def _rasgos_fase3(img):
    """φ (GMM-3) replaces channel 1 (intensity rank, coupled to the prior)."""
    a = _norm_pct(img)
    base = _rasgos(a)
    phi = _fase_phi3(a)[..., None]
    return np.concatenate([phi, base[..., 1:]], axis=-1)


def _frac_mixp(p):
    """Fraction = weight of the high mode of the posterior mixture (phase unmixing)."""
    if np.std(p) < 0.02:
        return float(np.mean(p > 0.5))
    pc = np.clip(p, 1e-3, 1 - 1e-3)
    z = np.log(pc / (1 - pc)).reshape(-1, 1)
    try:
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(2, random_state=0, max_iter=200).fit(z)
        w, mus = g.weights_.ravel(), g.means_.ravel()
        return float(w[int(np.argmax(mus))])
    except Exception:
        return float(np.mean(p > 0.5))


def _sep_mixpg(p):
    """Separation of the modes of the posterior mixture (phase identifiability)."""
    if np.std(p) < 0.02:
        return 0.0
    pc = np.clip(p, 1e-3, 1 - 1e-3)
    z = np.log(pc / (1 - pc)).reshape(-1, 1)
    try:
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(2, random_state=0, max_iter=200).fit(z)
        mus = g.means_.ravel()
        order = np.argsort(mus)
        mu_lo = 1.0 / (1.0 + np.exp(-mus[order[0]]))
        mu_hi = 1.0 / (1.0 + np.exp(-mus[order[1]]))
        return float(mu_hi - mu_lo)
    except Exception:
        return 0.0


def _frac_mixpg(p):
    """Unmix ONLY if the modes are identifiable (confidence bands 0.2/0.8)."""
    if np.std(p) < 0.02:
        return float(np.mean(p > 0.5))
    pc = np.clip(p, 1e-3, 1 - 1e-3)
    z = np.log(pc / (1 - pc)).reshape(-1, 1)
    try:
        from sklearn.mixture import GaussianMixture
        g = GaussianMixture(2, random_state=0, max_iter=200).fit(z)
        w, mus = g.weights_.ravel(), g.means_.ravel()
        order = np.argsort(mus)
        mu_lo = 1.0 / (1.0 + np.exp(-mus[order[0]]))
        mu_hi = 1.0 / (1.0 + np.exp(-mus[order[1]]))
        if mu_lo <= 0.2 and mu_hi >= 0.8:
            return float(w[order[1]])
    except Exception:
        pass
    return float(np.mean(p > 0.5))


def _fda_swap(src, tgt, beta):
    """Low-frequency amplitude of tgt on the phase of src (FDA, Yang & Soatto 2020)."""
    Fs = np.fft.fft2(src)
    Ft = np.fft.fft2(tgt)
    As, ph = np.abs(Fs), np.angle(Fs)
    At = np.abs(Ft)
    h, w = src.shape
    bh = max(1, int(beta * h / 2))
    bw = max(1, int(beta * w / 2))
    As_s = np.fft.fftshift(As)
    At_s = np.fft.fftshift(At)
    As_s[h // 2 - bh:h // 2 + bh, w // 2 - bw:w // 2 + bw] = At_s[h // 2 - bh:h // 2 + bh,
                                                                   w // 2 - bw:w // 2 + bw]
    As2 = np.fft.ifftshift(As_s)
    return np.fft.ifft2(As2 * np.exp(1j * ph)).real


def _hist_match(src, tgt):
    """Monotonic warp: CDF of src -> CDF of tgt (histogram matching)."""
    s_vals, bin_idx, s_cnt = np.unique(src.ravel(), return_inverse=True, return_counts=True)
    t_vals, t_cnt = np.unique(tgt.ravel(), return_counts=True)
    s_q = np.cumsum(s_cnt).astype(np.float64)
    s_q /= s_q[-1]
    t_q = np.cumsum(t_cnt).astype(np.float64)
    t_q /= t_q[-1]
    mapped = np.interp(s_q, t_q, t_vals)
    return mapped[bin_idx].reshape(src.shape)


def _bosque(X, y, trees=N_ESTIMADORES, depth=MAX_DEPTH, leaf=MIN_SAMPLES_LEAF, seed=SEMILLA):
    return RandomForestClassifier(n_estimators=trees, max_depth=depth, min_samples_leaf=leaf,
                                  class_weight="balanced", n_jobs=-1, random_state=seed).fit(X, y)


def _muestrear(feat, lab, rng, n=PIXELES_POR_IMAGEN):
    idx = rng.choice(lab.size, size=min(n, lab.size), replace=False)
    return feat.reshape(-1, feat.shape[-1])[idx], np.asarray(lab).reshape(-1)[idx]


def _pos_de(bosque):
    return int(np.flatnonzero(bosque.classes_)[0]) if len(bosque.classes_) > 1 else None


class Metodo:
    def fit(self, ent):
        rng = np.random.default_rng(SEMILLA)
        self.imagenes = []  # (img in [0,1], bool mask)
        xs, ys = [], []
        for r in ent.regions:
            img = _norm_pct(ent.image(r["roi"], VISTA))
            lab = np.asarray(ent.label(r["roi"]), dtype=bool)
            self.imagenes.append((img, lab))
            if MODE in ("fase", "fase_mixp", "fase_mixpg", "fase_mixpg_r"):
                f = _rasgos_fase(img)
            elif MODE == "fase3":
                f = _rasgos_fase3(img)
            else:
                f = _rasgos(img)
            x, y = _muestrear(f, lab, rng)
            xs.append(x)
            ys.append(y)
        self.media = float(np.mean([lab.mean() for _, lab in self.imagenes]))
        X, y = np.concatenate(xs), np.concatenate(ys)
        self.bosque = _bosque(X, y)
        self.pos = _pos_de(self.bosque)
        if MODE == "ens":
            self.bosques = [self.bosque]
            for cual in ("local", "hp"):
                xs2, ys2 = [], []
                for r in ent.regions:
                    img0 = ent.image(r["roi"], VISTA)
                    x, y = _muestrear(_rasgos_norm(img0, cual), ent.label(r["roi"]), rng)
                    xs2.append(x)
                    ys2.append(y)
                self.bosques.append(_bosque(np.concatenate(xs2), np.concatenate(ys2)))
        if MODE == "coral":
            self.mu_tr = X.mean(0)
            C = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-3
            w, V = np.linalg.eigh(C)
            self.Ctr_half = V @ np.diag(np.sqrt(np.maximum(w, 1e-8))) @ V.T

    def _p_de(self, feats, bosque=None):
        b = bosque if bosque is not None else self.bosque
        pos = _pos_de(b)
        f = feats.reshape(-1, feats.shape[-1])
        n = f.shape[0]
        if n > SUBMUESTRA_PREDICCION:
            idx = np.random.default_rng(SEMILLA + 1).choice(n, size=SUBMUESTRA_PREDICCION, replace=False)
        else:
            idx = np.arange(n)
        p = b.predict_proba(f[idx])[:, pos] if pos is not None else np.zeros(len(idx))
        return p, idx, f

    def _fraccion_estilo(self, tgt):
        modo = MODE.split("_")[0]
        rng = np.random.default_rng(SEMILLA + 3)
        xs, ys = [], []
        for img, lab in self.imagenes:
            styled = _fda_swap(img, tgt, BETA_FDA) if modo == "fda" else _hist_match(img, tgt)
            x, y = _muestrear(_rasgos(styled), lab, rng)
            xs.append(x)
            ys.append(y)
        b = _bosque(np.concatenate(xs), np.concatenate(ys))
        p, idx, _ = self._p_de(_rasgos(tgt), b)
        return float(np.mean(p > 0.5))

    def _fraccion_st(self, tgt):
        feats = _rasgos(tgt)
        p0, idx, f = self._p_de(feats)
        hi = np.where(p0 >= P_HI)[0]
        lo = np.where(p0 <= P_LO)[0]
        if len(hi) < 2000:
            k = max(2000, int(0.10 * len(p0)))
            hi = np.where(p0 >= np.sort(p0)[-k])[0]
        if len(lo) < 2000:
            k = max(2000, int(0.10 * len(p0)))
            lo = np.where(p0 <= np.sort(p0)[k - 1])[0]
        X_p = np.concatenate([f[idx[hi]], f[idx[lo]]])
        y_p = np.concatenate([np.ones(len(hi), dtype=bool), np.zeros(len(lo), dtype=bool)])
        rng = np.random.default_rng(SEMILLA + 6)
        Xo, yo = [], []
        for img, lab in self.imagenes:
            x, y = _muestrear(_rasgos(img), lab, rng, n=max(4000, len(y_p)))
            Xo.append(x)
            yo.append(y)
        Xo, yo = np.concatenate(Xo), np.concatenate(yo)
        m = min(len(Xo), len(y_p))
        X = np.concatenate([X_p, Xo[:m]])
        y = np.concatenate([y_p, yo[:m]])
        b = _bosque(X, y, trees=ADAPT_TREES, depth=ADAPT_DEPTH, leaf=ADAPT_LEAF, seed=SEMILLA + 7)
        pos = _pos_de(b)
        p_new = b.predict_proba(f[idx])[:, pos] if pos is not None else np.zeros(len(idx))
        return float(np.mean(p_new > 0.5))

    def _fraccion_coral(self, tgt):
        feats = _rasgos(tgt)
        p, idx, f = self._p_de(feats)
        Xte = f[idx]
        mu_te = Xte.mean(0)
        C_te = np.cov(Xte, rowvar=False) + np.eye(Xte.shape[1]) * 1e-3
        w, V = np.linalg.eigh(C_te)
        Cte_inv_half = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-8))) @ V.T
        T = self.Ctr_half @ Cte_inv_half
        Xc = (f - mu_te) @ T.T + self.mu_tr
        pc = self.bosque.predict_proba(Xc[idx])[:, self.pos] if self.pos is not None else np.zeros(len(idx))
        return float(np.mean(pc > 0.5))

    def _fraccion_una(self, tgt01, modo):
        if modo in ("fda", "hist"):
            return self._fraccion_estilo(tgt01)
        if modo == "st":
            return self._fraccion_st(tgt01)
        if modo == "coral":
            return self._fraccion_coral(tgt01)
        if modo == "ens":
            ps = []
            for i, cual in enumerate(("pct", "local", "hp")):
                p, idx, _ = self._p_de(_rasgos_norm(tgt01 * 255.0, cual), self.bosques[i])
                ps.append(p)
            p = np.mean(ps, axis=0)
            return float(np.mean(p > 0.5))
        p, _, _ = self._p_de(_rasgos(tgt01))
        return float(np.mean(p > 0.5))

    def decidir(self, replay):
        obs = replay.request(VISTA)
        img = np.asarray(obs.image, dtype=np.float64)
        tgt = _norm_pct(img)

        if MODE in ("fda", "hist", "fda_st", "hist_st"):
            if MODE.endswith("_st"):
                estilo = MODE.split("_")[0]
                frac0 = self._fraccion_estilo(tgt)  # trains the style random forest; reused below
                # recompute the style p for the adapter
                modo_e = estilo
                rng = np.random.default_rng(SEMILLA + 3)
                xs, ys = [], []
                for im0, lab in self.imagenes:
                    styled = _fda_swap(im0, tgt, BETA_FDA) if modo_e == "fda" else _hist_match(im0, tgt)
                    x, y = _muestrear(_rasgos(styled), lab, rng)
                    xs.append(x)
                    ys.append(y)
                b = _bosque(np.concatenate(xs), np.concatenate(ys))
                feats = _rasgos(tgt)
                p0, idx, f = self._p_de(feats, b)
                # self-training on the p of the stylized model
                hi = np.where(p0 >= P_HI)[0]
                lo = np.where(p0 <= P_LO)[0]
                if len(hi) < 2000:
                    k = max(2000, int(0.10 * len(p0)))
                    hi = np.where(p0 >= np.sort(p0)[-k])[0]
                if len(lo) < 2000:
                    k = max(2000, int(0.10 * len(p0)))
                    lo = np.where(p0 <= np.sort(p0)[k - 1])[0]
                X_p = np.concatenate([f[idx[hi]], f[idx[lo]]])
                y_p = np.concatenate([np.ones(len(hi), bool), np.zeros(len(lo), bool)])
                rng2 = np.random.default_rng(SEMILLA + 6)
                Xo, yo = [], []
                for im0, lab in self.imagenes:
                    styled = _fda_swap(im0, tgt, BETA_FDA) if modo_e == "fda" else _hist_match(im0, tgt)
                    x, y = _muestrear(_rasgos(styled), lab, rng2, n=max(4000, len(y_p)))
                    Xo.append(x)
                    yo.append(y)
                Xo, yo = np.concatenate(Xo), np.concatenate(yo)
                m = min(len(Xo), len(y_p))
                X = np.concatenate([X_p, Xo[:m]])
                y = np.concatenate([y_p, yo[:m]])
                b2 = _bosque(X, y, trees=ADAPT_TREES, depth=ADAPT_DEPTH, leaf=ADAPT_LEAF,
                             seed=SEMILLA + 7)
                pos = _pos_de(b2)
                p = b2.predict_proba(f[idx])[:, pos] if pos is not None else np.zeros(len(idx))
                frac = float(np.mean(p > 0.5))
            else:
                frac = self._fraccion_estilo(tgt)
                p, _, _ = self._p_de(_rasgos(tgt))
        elif MODE in ("fase", "fase_mixp", "fase_mixpg", "fase_mixpg_r"):
            p, _, _ = self._p_de(_rasgos_fase(img))
            if MODE == "fase_mixpg_r":
                frac = _frac_mixpg(p)
                return {"fraction": float(np.clip(frac, 0, 1)), "accept": True,
                        "risk": float(1.0 - _sep_mixpg(p))}
            if MODE == "fase_mixpg":
                frac = _frac_mixpg(p)
            elif MODE == "fase_mixp":
                frac = _frac_mixp(p)
            else:
                frac = float(np.mean(p > 0.5))
        elif MODE == "fase3":
            p, _, _ = self._p_de(_rasgos_fase3(img))
            frac = float(np.mean(p > 0.5))
        elif MODE == "st":
            frac = self._fraccion_st(tgt)
            p, _, _ = self._p_de(_rasgos(tgt))
        elif MODE == "coral":
            frac = self._fraccion_coral(tgt)
            p, _, _ = self._p_de(_rasgos(tgt))
        elif MODE == "ens":
            ps = []
            for i, cual in enumerate(("pct", "local", "hp")):
                p_i, _, _ = self._p_de(_rasgos_norm(img, cual), self.bosques[i])
                ps.append(p_i)
            p = np.mean(ps, axis=0)
            frac = float(np.mean(p > 0.5))
        elif MODE == "memo":
            fr = []
            for k in range(4):
                t = np.rot90(tgt, k)
                for g in (0.85, 1.18):
                    tg = np.clip(_norm_pct(t ** g), 0, 1)
                    fr.append(self._fraccion_una(tg, MEMO_BASE))
            frac, sd = float(np.mean(fr)), float(np.std(fr))
            p, _, _ = self._p_de(_rasgos(tgt))
            return {"fraction": float(np.clip(frac, 0, 1)), "accept": bool(sd < 0.02),
                    "risk": float(sd)}
        else:
            p, _, _ = self._p_de(_rasgos(tgt))
            frac = float(np.mean(p > 0.5))

        risk = float(np.mean(4 * p * (1 - p)))
        return {"fraction": float(np.clip(frac, 0, 1)), "accept": True, "risk": risk}
