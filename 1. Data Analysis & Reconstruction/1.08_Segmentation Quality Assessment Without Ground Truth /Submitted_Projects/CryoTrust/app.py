"""Local-only blind review of Dataset 3. Run python app.py --help."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from PIL import Image

from quality import rank_masks
from ranking_handoff import check_folder
from prepare import prepare_run
from review import read, review
from structural_diagnostics import diagnostics, pixel_size
from experiments import build_catalog, check_snapshot, freeze, make_template
from viewer_data import METHODS, display_image, load_case, manifest, ranked_case, vacuum_statistics

ROOT = Path(__file__).resolve().parent
# Bump when the evidence or review workflow changes. Keep input hashes independent.
REVIEW_PROTOCOL = 2
STATIC = {'/profiles.js': ('profiles.js', 'text/javascript'),
          '/profiles.css': ('profiles.css', 'text/css'),
          '/independent': ('independent.html', 'text/html'),
          '/independent.js': ('independent.js', 'text/javascript'),
          '/independent.css': ('independent.css', 'text/css'),
          '/demo.css': ('demo.css', 'text/css'),
          '/demo.js': ('demo.js', 'text/javascript'),
          '/methods.css': ('methods.css', 'text/css'),
          '/methods.js': ('methods.js', 'text/javascript'),
          '/science.js': ('science.js', 'text/javascript'),
          '/': ('index.html', 'text/html'), '/viewer.js': ('viewer.js', 'text/javascript'),
          '/viewer.css': ('viewer.css', 'text/css')}


def png(pixels):
    out = BytesIO()
    Image.fromarray(pixels).save(out, format='PNG', compress_level=1)
    return base64.b64encode(out.getvalue()).decode('ascii')


def overlay_payload(image, masks):
    """Shared by the ranked case and the post-observation online and offline views."""
    return dict(masks={s: png(m.astype('uint8')) for s, m in masks.items()},
                vacuum=vacuum_statistics(image, masks))


class Viewer:
    def __init__(self, root, folder=None, bundle=None, ranking_runs=None):
        self.root = root
        self.index = manifest(root)
        self.catalog = build_catalog(root, self.index, folder, bundle, ranking_runs)
        self.runs = self.catalog['runs']
        self.saved = {c['id']: c for c in self.runs.get('score', [])}
        self.lock = Lock()

    def measurements(self, ident):
        item = self.index[ident]
        image, masks = load_case(self.root, item)
        batch = next((p for p in item['image'].split('/') if p.startswith('batch_')), '')
        bits = image.itemsize * 8
        if self.saved:
            saved = self.saved[ident]
            first = saved['rows'][0]
            _, heat = review(image, list(masks.values()))
            if (bits != first['bits'] or batch != first['batch']
                    or abs(float(heat.mean()) - saved['mean']) > 1e-9
                    or any(int((masks[r['label']] == 2).sum()) != r['lamella_px']
                           or int((masks[r['label']] == 3).sum()) != r['defect_px']
                           for r in saved['rows'])):
                raise ValueError(f'{ident} · saved measurements differ from these TIFFs')
            local = None
        else:
            rows, heat = rank_masks(image, list(masks.values()))
            rows.sort(key=lambda r: r['label'])
            local = {m: ranked_case(ident, rows, m, float(heat.mean())) for m in METHODS}
        return image, masks, batch, bits, heat, local

    def verify_images(self, *, grouped=False):
        meta = self.catalog['experiment']
        if grouped:
            from grouped_validation import check_methods, split_frames, thumbnail
            from research_ranking import checked_scores
            from viewer_data import RESEARCH, SLOTS
            from experiments import canonical, sha
            check_methods(meta)
            frames, depths, trials = {}, {}, []
            exported = {name: {(c['id'], r['label']): r['method_score']
                               for c in self.runs[name] for r in c['rows']} for name in RESEARCH}
        digest = hashlib.sha256()
        for ident in sorted(self.index):
            if grouped:
                image, masks = load_case(self.root, self.index[ident])
                values = checked_scores(image, masks, self.saved[ident], trials=True)
                for j, slot in enumerate(SLOTS):
                    row = {k: float(v[j]) for k, v in values.items()}
                    for name, rule in zip(RESEARCH, ('boundary', 'three_way')):
                        if row[rule] != exported[name][ident, slot]:
                            raise ValueError(f'{ident} · {slot} · {name} differs from TIFF scoring')
                    trials.append(dict(image_id=ident, label=slot, **row))
                frames[ident] = thumbnail(image)
                depths[ident] = image.itemsize * 8
                if len(frames) % 25 == 0:
                    print(f'Verified {len(frames)}/{len(self.index)} research cases', flush=True)
            else:
                image, masks, *_ = self.measurements(ident)
            for slot, pixels in [('image',image), *masks.items()]:
                digest.update(json.dumps([ident,slot,pixels.shape,pixels.dtype.str]).encode())
                digest.update(pixels.tobytes())
        meta['pixels_sha256'] = digest.hexdigest()
        if grouped:
            meta['viewer_experiment_id'] = meta['experiment_id']
            split, meta['grouped'] = split_frames(frames, depths)
            self.catalog['grouped_tables'] = {'split.csv': split, 'trials.csv': trials}
            for name in ('research_ranking.py', 'grouped_validation.py'):
                meta['source_hashes'][name] = sha(ROOT/name)
            meta['experiment_id'] = hashlib.sha256(canonical([
                meta['experiment_id'], meta['pixels_sha256'], meta['source_hashes'],
                meta['grouped'], self.catalog['grouped_tables']])).hexdigest()[:16]

    def independent(self, stage, ident):
        """Each review step returns only the evidence requested for that step."""
        if stage == 'raw':
            image = read(self.root / self.index[ident]['image'])
            return dict(bits=image.itemsize * 8, image=png(display_image(image)))
        if stage == 'overlays':
            return overlay_payload(*load_case(self.root, self.index[ident]))
        if stage == 'masks':
            _, masks = load_case(self.root, self.index[ident])
            return {s: png(m.astype('uint8')) for s, m in masks.items()}
        if self.runs:
            cases = {k: next(c for c in queue if c['id'] == ident)
                     for k, queue in self.runs.items()}
        else:
            cases = self.measurements(ident)[-1]
        methods = self.catalog['experiment']['methods']
        return [dict(name=methods[k]['name'], gap=c['gap'],
                     leaders=[r['label'] for r in c['rows'] if r['rank'] == 1 or r['tied_first']])
                for k, c in cases.items()]

    def case(self, ident):
        image, masks, batch, bits, heat, local = self.measurements(ident)
        return dict(id=ident, batch=batch, bits=bits, local=local,
                    structure=diagnostics(image, masks, pixel_size(self.root / self.index[ident]['image'])),
                    image=png(display_image(image)),
                    votes=png((heat * 4).astype('uint8')), **overlay_payload(image, masks))


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, content, mime, status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        # Only the listed UI assets and manifest-indexed cases are served.
        if self.headers.get('Host') not in self.server.hosts:
            return self.send_error(403)
        path = urlsplit(self.path).path
        viewer = self.server.viewer
        try:
            if path in STATIC:
                name, mime = STATIC[path]
                return self.send_bytes((ROOT / 'viewer' / name).read_bytes(), mime)
            parts = path.split('/')
            if path == '/api/independent':
                meta = viewer.catalog['experiment']
                data = dict(ids=sorted(viewer.index), protocol=REVIEW_PROTOCOL,
                            experiment=meta['experiment_id'],
                            run=meta['run_id'], inputs=meta.get('prepared_inputs_sha256'))
            elif (len(parts) == 4 and parts[1] == 'api'
                  and parts[2] in ('raw', 'masks', 'overlays', 'results') and parts[3] in viewer.index):
                with viewer.lock:
                    data = viewer.independent(parts[2], parts[3])
            elif path == '/api/index':
                data = viewer.catalog
            elif path.startswith('/api/case/') and path[10:] in viewer.index:
                with viewer.lock:
                    data = viewer.case(path[10:])
            else:
                return self.send_error(404)
            self.send_bytes(json.dumps(data, allow_nan=False).encode(), 'application/json')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except OSError:
            self.send_bytes(b'{"error":"Image unavailable. Check local TIFF files."}', 'application/json', 422)
        except ValueError as exc:
            self.send_bytes(json.dumps({'error': str(exc)}).encode(), 'application/json', 422)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'dataset3', help='Extracted TIFF directory')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--prepare', action='store_true', help='Build or reuse rankings from extracted TIFFs')
    source.add_argument('--preview', action='store_true', help='Score just the open image')
    parser.add_argument('--cache', type=Path, default=ROOT / 'outputs/prepared',
                        help='Content-addressed cache for extracted TIFF runs')
    source.add_argument('--run', type=Path, help='Directory with both original quality.py CSVs')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--bundle', type=Path, help='Directory with methods.json and signal CSVs')
    parser.add_argument('--ranking-runs', type=Path, nargs=2, metavar=('COMBINED','CONTRAST'),
                        help='Require both full team ranking exports to match the blind run')
    parser.add_argument('--verify-images', action='store_true', help='Check all TIFFs and hash decoded pixels')
    parser.add_argument('--grouped', action='store_true',
                        help='Freeze the Dataset 3 similarity split and six fixed research rules')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--research-bundle', type=Path, metavar='DIR',
                      help='Generate Boundary Blend and Chelsea 50/40/10 for use with --bundle')
    mode.add_argument('--template', type=Path, help='Write a blank algorithm handoff and exit')
    mode.add_argument('--freeze', type=Path, help='Export rankings, queues and a manifest, then exit')
    mode.add_argument('--check-snapshot', type=Path, help='Check an earlier snapshot against this run')
    mode.add_argument('--check-handoff', type=Path, help='Validate a mixed-method single-image sample and exit')
    mode.add_argument('--validate', action='store_true', help='Validate inputs and exit')
    args = parser.parse_args()
    if args.grouped and not (args.freeze or args.check_snapshot):
        parser.error('--grouped requires --freeze or --check-snapshot')
    run = args.run
    prepared = False
    try:
        if not args.preview and run is None:
            legacy = ROOT / 'outputs/viewer-run'
            if not args.prepare and args.data == ROOT / 'dataset3' and legacy.is_dir():
                run = legacy
            else:
                run = prepare_run(args.data, args.cache)
                prepared = True
        viewer = Viewer(args.data, run, args.bundle, args.ranking_runs)
        if prepared:
            viewer.catalog['experiment']['prepared_inputs_sha256'] = run.name
        if args.check_snapshot:
            saved = json.loads((args.check_snapshot / 'manifest.json').read_text(encoding='utf-8'))
            if not isinstance(saved, dict):
                raise ValueError('Invalid snapshot manifest')
            args.verify_images = args.verify_images or 'pixels_sha256' in saved
            args.grouped = args.grouped or 'grouped' in saved
        if args.grouped and (not args.bundle or args.preview):
            parser.error('--grouped requires a saved base and the research --bundle')
        args.verify_images = args.verify_images or args.grouped
        if args.verify_images:
            viewer.verify_images(grouped=args.grouped)
        if args.check_handoff:
            check_folder(viewer.runs, args.check_handoff)
            print('Verified one sample · 8 ranking rows · 2 priority rows')
            return
        if args.check_snapshot:
            check_snapshot(viewer.catalog, args.check_snapshot, saved)
        meta = viewer.catalog['experiment']
        if args.research_bundle:
            from research_ranking import make_bundle
            make_bundle(args.data, viewer.catalog, args.research_bundle)
            print(f"Base {meta['base_run_id']} · load with --bundle {args.research_bundle}")
            return
        if args.template:
            make_template(viewer.catalog, args.template)
        if args.freeze:
            freeze(viewer.catalog, args.freeze)
        if args.validate or args.freeze or args.template or args.check_snapshot:
            print(f"Run {meta['run_id']} · {meta['cases']} cases · {len(meta['methods'])} methods"
                  f" · {len(meta['features'])} additional features · "
                  f"{'TIFFs verified' if args.verify_images else 'tables only'}")
            return
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f'Check data.csv, TIFFs and extended quality.py files: {exc}')
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.viewer = viewer
        port = server.server_port
        server.hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        print(f'CryoTrust at http://127.0.0.1:{port} · {len(viewer.index)} cases · '
              f'{run or "live scoring"}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
