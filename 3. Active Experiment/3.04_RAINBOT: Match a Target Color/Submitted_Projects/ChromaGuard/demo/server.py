#!/usr/bin/env python3
"""Loopback-only ChromaGuard POC server. The browser simulator needs no model.
Actual inference is enabled only for a locally saved, benchmark-matched candidate.
"""
import argparse, base64, binascii, hashlib, importlib.util, json, math, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent
MAX_BODY = 36 * 1024 * 1024
EXPECTED_MODEL = '4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Engine:
    def __init__(self, project):
        self.ready = False
        self.error = 'No benchmark-matched v0.3 candidate loaded.'
        self.lock = Lock()
        try:
            import numpy as np
            import cv2
            self.np, self.cv2 = np, cv2
            project = Path(project).expanduser().resolve()
            variant = project / 'variants_v03' / 'learned.py'
            model = variant.with_name('detector_v03.npz')
            results = json.loads((project / 'results_v03.json').read_text(encoding='utf-8-sig'))
            self.model_sha = digest(model)
            self.filter_sha = digest(variant)
            if self.model_sha != EXPECTED_MODEL:
                raise ValueError('Model differs from the recorded v0.3 model SHA-256.')
            if not any(row.get('status') == 'ok' and row.get('candidate') == 'learned'
                       and row.get('mode') == 'hard' and row.get('seed') == 17
                       and row.get('model_sha256') == self.model_sha
                       and row.get('filter_sha256') == self.filter_sha for row in results):
                raise ValueError('No successful benchmark entry matches this filter and model.')
            spec = importlib.util.spec_from_file_location('verified_local_chromaguard', variant)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if not module.MODEL_ENABLED:
                raise ValueError('The selected filter has not enabled the learned model.')
            # Load the saved model now, not on the first demonstration request.
            module._model_probs(np.zeros((1, 66), dtype=np.float32))
            self.module = module
            self.ready = True
            self.error = None
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def status(self):
        return {'ready': self.ready, 'error': self.error,
                'model_sha256': getattr(self, 'model_sha', None),
                'filter_sha256': getattr(self, 'filter_sha', None)}

    def infer(self, payload):
        if not self.ready:
            raise RuntimeError(self.error)
        np, cv2 = self.np, self.cv2
        image = payload.get('image')
        if not isinstance(image, str) or not image.startswith('data:image/png;base64,'):
            raise ValueError('Expected PNG data URL.')
        blob = base64.b64decode(image.split(',', 1)[1], validate=True)
        # Check PNG dimensions before decoding large input.
        if len(blob) < 24 or blob[:8] != b'\x89PNG\r\n\x1a\n':
            raise ValueError('Invalid PNG.')
        width, height = int.from_bytes(blob[16:20], 'big'), int.from_bytes(blob[20:24], 'big')
        if not (16 <= width <= 4096 and 16 <= height <= 4096 and width * height <= 8_000_000):
            raise ValueError('Image dimensions exceed safe demo limits (8 megapixels).')
        bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('Image decoding failed.')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        info = payload.get('info')
        if not isinstance(info, dict):
            raise ValueError('Geometry must be a JSON object.')
        wells, radius, plastic = info.get('wells'), info.get('radius'), info.get('plastic')
        if not isinstance(wells, dict) or not 1 <= len(wells) <= 96:
            raise ValueError('Expected 1–96 named well coordinates.')
        if not isinstance(plastic, list) or len(plastic) != 3 or not all(isinstance(x,(int,float)) and math.isfinite(x) and 1 <= x <= 255 for x in plastic):
            raise ValueError('plastic must contain three RGB values in [1,255].')
        normalized_wells, normalized_radius = {}, {}
        for key, xy in wells.items():
            if not isinstance(key, str) or not 1 <= len(key) <= 16 or not isinstance(xy, list) or len(xy) != 2:
                raise ValueError('Invalid well identifier or coordinate.')
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy):
                raise ValueError('Nonfinite well coordinate.')
            x,y = (int(round(v)) for v in xy)
            r = radius.get(key) if isinstance(radius,dict) else radius
            if not isinstance(r,(int,float)) or not math.isfinite(r) or not 3 <= r <= 256:
                raise ValueError('Well radius must be between 3 and 256 pixels.')
            r = int(round(r))
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError('Well centre outside image.')
            normalized_wells[key], normalized_radius[key] = (x,y),r
        start = time.perf_counter()
        with self.lock:
            corrected, flags = self.module.correct(rgb, {'wells': normalized_wells, 'radius': normalized_radius, 'plastic': plastic})
        elapsed = (time.perf_counter() - start) * 1000
        ok, encoded = cv2.imencode('.png', cv2.cvtColor(corrected, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError('Could not encode model output.')
        return {'image': 'data:image/png;base64,' + base64.b64encode(encoded).decode('ascii'),
                'flags': [str(x) for x in flags], 'ms': elapsed, 'model_sha256': self.model_sha}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default=str(Path.home() / 'ChromaGuard-Qatar'))
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    engine = Engine(args.project)
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == '/api/status':
                self.send_json(200,engine.status()); return
            if self.path in ('/','/index.html'):
                body = (ROOT/'index.html').read_bytes()
                self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store')
                self.end_headers(); self.wfile.write(body); return
            self.send_error(404)
        def do_POST(self):
            if self.path != '/api/infer':
                self.send_error(404); return
            origin = self.headers.get('Origin')
            # No cross-origin access: use the page served by this server.
            if origin and origin not in (f'http://127.0.0.1:{args.port}', f'http://localhost:{args.port}'):
                self.send_json(403,{'error':'Open the website at the loopback server address.'}); return
            if not engine.ready:
                self.send_json(503,{'error':engine.error}); return
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= MAX_BODY:
                    raise ValueError('Request too large or empty.')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload,dict):
                    raise ValueError('Expected JSON object.')
                self.send_json(200,engine.infer(payload))
            except (ValueError, TypeError, KeyError, binascii.Error) as exc:
                self.send_json(400,{'error':str(exc)})
            except Exception as exc:
                self.send_json(500,{'error':f'{type(exc).__name__}: {exc}'})
    print(f'ChromaGuard Research Studio: http://127.0.0.1:{args.port}', flush=True)
    print('Actual v0.3 model: ' + ('READY · hash matched' if engine.ready else f'NOT LOADED · {engine.error}'), flush=True)
    print('Browser simulation is available regardless of model status. Ctrl+C to stop.', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()

if __name__ == '__main__':
    main()
