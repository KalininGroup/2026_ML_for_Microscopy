"""Build a content-addressed blind run from the extracted Dataset 3 release."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import canonical, runtime, sha, write_json
from quality import write_run
from viewer_data import SLOTS, load_case, manifest, saved_runs

TABLES = ('ranking.csv', 'priority.csv')


def fingerprint(root, index):
    """Hash only the input files named by the blind manifest."""
    digest = hashlib.sha256()
    code = {name: sha(Path(__file__).with_name(name)) for name in
            ('quality.py', 'review.py', 'viewer_data.py', 'prepare.py')}
    digest.update(canonical([runtime(), code, sha(root / 'data.csv')]))
    seen = set()
    for ident, item in index.items():
        for field in ['image', *('label_'+s for s in SLOTS)]:
            path = (root / item.get(field, '')).resolve()
            if (not path.is_relative_to(root) or path.suffix.lower() not in ('.tif', '.tiff')
                    or not path.is_file() or path in seen):
                raise ValueError(f'{ident} · {field} needs a distinct TIFF inside the dataset')
            seen.add(path)
            digest.update(canonical([ident, field, sha(path)]))
    return digest.hexdigest()


def prepare_run(root, cache):
    root = root.resolve()
    index = manifest(root)
    key = fingerprint(root, index)
    target = cache / key
    if target.exists():
        hashes = json.loads((target / 'tables.json').read_text())
        for name in TABLES:
            if sha(target / name) != hashes.get(name):
                raise ValueError(f'Cached {name} changed. Choose a fresh --cache directory.')
        print(f'Reusing {len(index)} cases · {key[:12]}', flush=True)
        return target

    cache.mkdir(parents=True, exist_ok=True)
    count = 0

    def load(item):
        nonlocal count
        count += 1
        if count == 1 or count % 10 == 0 or count == len(index):
            print(f'Scoring image {count}/{len(index)}', flush=True)
        image, masks = load_case(root, item)
        if image.dtype.kind != 'u' or image.itemsize not in (1, 2):
            raise ValueError(f"{item['image_id']} · expected unsigned 8-bit or 16-bit SEM")
        return image, list(masks.values())

    # Never expose a partially computed run, even on interruption.
    with TemporaryDirectory(dir=cache) as temp:
        run = Path(temp) / 'tables'
        write_run(index.values(), load, run)
        saved_runs(run, index)
        if fingerprint(root, manifest(root)) != key:
            raise ValueError('Inputs changed during scoring. Repeat the run.')
        write_json(run / 'tables.json', {name: sha(run / name) for name in TABLES})
        run.rename(target)
    return target
