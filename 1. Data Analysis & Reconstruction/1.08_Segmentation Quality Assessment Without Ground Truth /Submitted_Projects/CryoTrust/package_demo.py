"""Create an offline source and TIFF handoff using only explicit blind inputs."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments import revision
from prepare import fingerprint
from viewer_data import manifest, SLOTS, load_case

ROOT = Path(__file__).resolve().parent
EXAMPLES = ('img_0015', 'img_0023', 'img_0014', 'img_0085')
CODE = ('demo.py', 'app.py', 'prepare.py', 'review.py', 'viewer_data.py', 'quality.py',
        'research_ranking.py', 'grouped_validation.py', 'structural_diagnostics.py',
        'experiments.py', 'ranking_handoff.py', 'requirements.txt', 'viewer/index.html', 'viewer/viewer.css',
        'viewer/profiles.js', 'viewer/profiles.css',
        'viewer/science.js', 'viewer/viewer.js', 'viewer/methods.css', 'viewer/methods.js',
        'viewer/demo.js', 'viewer/independent.html','viewer/independent.css','viewer/independent.js',
               'viewer/demo.css')


def check_guide_links(guides, files):
    """Check the bundled guides' relative inline links and simple heading anchors."""
    for name, text in guides.items():
        for link in re.findall(r'\]\(([^)\s]+)\)', text):
            if '://' in link or link.startswith('mailto:'):
                continue
            target, _, anchor = link.partition('#')
            target = target or name
            if target not in files:
                raise ValueError(f'{name} links to missing file {target}')
            if anchor:
                headings = re.findall(r'^#+\s+(.+)$', guides.get(target, ''), re.M)
                if not any(re.sub(r'[^\w -]', '', h.lower()).replace(' ', '-') == anchor
                           for h in headings):
                    raise ValueError(f'{name} links to missing heading {link}')


def package(data, target, full=False):
    data = data.resolve()
    index = manifest(data)
    if not full:
        if not set(EXAMPLES) <= index.keys():
            raise ValueError('The four example IDs are required for a guided package')
        index = {i: index[i] for i in EXAMPLES}
    fingerprint(data, index)
    fields = ['image', *('label_'+s for s in SLOTS)]
    if full:
        # The base run ID covers the original bytes, including CSV line endings.
        if set(next(iter(index.values()))) != {'image_id', *fields}:
            raise ValueError('Full packages require a blind manifest without additional columns')
        manifest_bytes = (data / 'data.csv').read_bytes()
    else:
        table = io.StringIO(newline='')
        writer = csv.DictWriter(table, fieldnames=['image_id', *fields], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(index.values())
        manifest_bytes = table.getvalue().encode()
    hashes = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / 'bundle.zip'
        with ZipFile(temp, 'w') as archive:
            def add(name, content):
                info = ZipInfo(name)
                info.external_attr = 0o100644 << 16
                archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=2)
                hashes[name] = hashlib.sha256(content).hexdigest()

            for name in CODE:
                add(name, (ROOT / name).read_bytes())
            scope = f'Included sample of {len(index)} images' if not full else f'All {len(index)} input images'
            intro = f'# CryoTrust · {scope}\n\n'
            guides = {name: (ROOT/name).read_text(encoding='utf-8')
                      for name in ('INDEPENDENT.md', 'VIEWER.md', 'INTEGRATION.md')}
            guides['README.md'] = intro + (ROOT/'DEMO.md').read_text(encoding='utf-8')
            # DEMO.md becomes the README in both viewer archives. CI lives in the repository.
            guides['VIEWER.md'] = guides['VIEWER.md'].replace('(DEMO.md)', '(README.md)').replace(
                '[CryoTrust checks workflow](.github/workflows/pr-checks.yml)',
                'CryoTrust checks workflow in the development repository')
            check_guide_links(guides, set(guides) | set(CODE))
            for name, text in guides.items():
                add(name, text.encode())
            add('dataset3/data.csv', manifest_bytes)
            for item in index.values():
                load_case(data, item)
                for field in fields:
                    path = Path(item[field])
                    if path.is_absolute() or '..' in path.parts or chr(92) in item[field]:
                        raise ValueError('Package paths must be relative to dataset3')
                    add('dataset3/'+path.as_posix(), (data / path).read_bytes())
            provenance = dict(revision=revision(), cases=len(index), sha256=hashes)
            add('source.json', json.dumps(provenance, sort_keys=True, indent=2).encode())
        temp.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT/'dataset3')
    parser.add_argument('--full', action='store_true', help='Package the entire input manifest')
    args = parser.parse_args()
    package(args.data, args.target, args.full)
    print(f'Created {args.target}')
