"""The AFM scan check, in the browser.
  python app.py            opens the app: drop .nhf scans on the page. Nothing leaves this computer.
  python app.py --build    rebuilds demo.html, the same page with simulated examples only (opens with a double click)"""
import base64, http.server, io, json, os, sys, tempfile, threading, webbrowser, numpy as np
import advise, afmq
HERE = os.path.dirname(os.path.abspath(__file__)); PORT = 8765; KEEP = ("Q", "corr", "real", "clean", "guard", "blur_nm", "tip_x", "tip_y", "loop_misfit", "tone", "scar", "frozen", "ring", "warnings")

def pack(z, n, lim): c = [(s - n) // 2 for s in z.shape]; z = z[c[0]:c[0] + n, c[1]:c[1] + n]; return base64.b64encode(np.clip(127.5 * (1 + z / lim), 0, 255).astype(np.uint8).tobytes()).decode()
def describe(f, b, size, n=128, lim=None, back=True):
    """Score one scan and prepare its pictures (a centre crop) and the curve behind Detail."""
    r = afmq.score(f, b, size); A, B = afmq.flatten(f), afmq.flatten(b); s = afmq.spectra(A, B, size); n = min(n, *A.shape); lim = lim or 3 * A.std()
    c = np.nan_to_num(afmq._band_mean(s["f"], np.clip(s["coh"], 0, 1), afmq.BAND)); clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v
    o = {k: r[k] if k == "warnings" else clean(round(float(r[k]), 4)) for k in KEEP}; o.update(n=n, nm=n * size / A.shape[1], f=pack(A, n, lim), curve=[round(float(x), 3) for x in c]); return dict(o, b=pack(B, n, lim)) if back else o

def build():
    import twin, metrics
    from scipy.ndimage import gaussian_filter as g
    z = twin.surface(11); base = dict(blur=11, noise=.05, pink=.04, R=8, hyst=0, seed=11)
    F = {"Noise": [dict(noise=v) for v in (.05, .1, .18, .3, .5)], "Slow feedback": [dict(blur=v) for v in (11, 18, 30, 50, 80)], "Blunt tip": [dict(R=v) for v in (8, 18, 30, 45, 70)], "Double tip": [dict(double=None if v is None else (14, 14, v)) for v in (None, .4, .2, .1, 0)],
         "Damaged lines": [dict(jumps=v) for v in (0, .03, .08, .16, .3)], "Interference": [dict(fringe=v) for v in (0, .07, .12, .2, .35)], "Smoothing": [dict(smooth=v) for v in (0, .7, 1.2, 2, 3)]}; D = {}; first = None
    for k, L in F.items():
        D[k] = []
        for kw in L:
            kw = dict(kw); sm = kw.pop("smooth", 0); f, b = twin.scan(z, **{**base, **kw}); f, b = (g(f, sm), g(b, sm)) if sm else (f, b); r = describe(f, b, 1000, lim=.95); first = first or r
            r.update(truth=round(twin.truth(f, z)["detail"], 3), ssim=round(metrics.panel(f, b, 1000)["SSIM"], 3), advice=advise.single(r, first)); D[k].append(r); print(k.ljust(14), kw or sm, "Q %.2f true %.2f SSIM %.2f blur %.0f tip %.1f %.1f |" % (r["Q"], r["truth"], r["ssim"], r["blur_nm"], r["tip_y"], r["tip_x"]), r["advice"]["do"], r["warnings"])
    S = {}
    for name, fn in (("The tip wears out", lambda u: dict(R=8 * 5 ** u)), ("The feedback drifts", lambda u: dict(blur=11 * (1 + .7 * u)))):
        R = [describe(*twin.scan(twin.surface(500 + i), **{**base, "seed": 500 + i, **fn(max(0, i - 7) / 12)}), 1000, n=96, lim=.95, back=False) for i in range(20)]; S[name] = dict(scans=R, advice=advise.series(R)); print(name, S[name]["advice"])
    page = open(os.path.join(HERE, "app_template.html")).read().replace("/*DATA*/null", json.dumps(dict(faults=D, series=S), separators=(",", ":"))); open(os.path.join(HERE, "demo.html"), "w").write(page); print("demo.html", round(len(page) / 1e6, 1), "MB")

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode(); self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def local(self): return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost") and self.headers.get("Origin", "http://127.0.0.1").split("//")[-1].split(":")[0] in ("127.0.0.1", "localhost")      # refuse other websites
    def do_GET(self):
        if not self.local() or self.path.split("?")[0] != "/": return self.send(b"not found", "text/plain", 404)
        self.send(open(os.path.join(HERE, "demo.html"), "rb").read().replace(b"const LIVE=false", b"const LIVE=true"), "text/html; charset=utf-8")
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if not self.local() or n > 300e6: return self.send(dict(error="refused"), code=403)
        data = self.rfile.read(n)
        try:
            if self.path == "/series": return self.send(advise.series(json.loads(data)))
            if self.path == "/npz": d = np.load(io.BytesIO(data), allow_pickle=False); f, b, size, when = d["forward"], d["backward"], float(d["size_nm"]), ""
            else:
                from extract import read_nhf
                with tempfile.NamedTemporaryFile(suffix=".nhf", delete=False) as t: t.write(data)
                try: o, m = read_nhf(t.name); f, b, size, when = o["topo_for"], o["topo_bac"], m["size_nm"], m["created"]
                finally: os.unlink(t.name)
            r = describe(f, b, size); r.update(advice=advise.single(r), when=when, size=size, pixels=int(f.shape[1])); self.send(r)
        except KeyError as e: self.send(dict(error="this file has no %s channel. Both height passes, forward and backward, are needed" % e), code=400)
        except Exception as e: self.send(dict(error="could not read this file (%s)" % type(e).__name__), code=400)

if __name__ == "__main__":
    if "--build" in sys.argv: build(); sys.exit()
    for port in range(PORT, PORT + 20):
        try: s = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler); break
        except OSError: pass
    print(f"AFM scan check is open at http://127.0.0.1:{port}  (Ctrl+C to stop)"); "--no-browser" in sys.argv or threading.Timer(.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    try: s.serve_forever()
    except KeyboardInterrupt: pass
