"""Build an offline evaluation companion from one checked snapshot and its report."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from evaluation_report import checked_rankings
from experiments import sha

ROOT = Path(__file__).resolve().parent
INTEGRATION_GUIDE = (
    'https://github.com/rulangyuezhao-cmd/microscopy-hackathon-3-1.8/'
    'blob/a9c35bb79c05076666242804ea33b6dcff3e15a0/INTEGRATION.md'
)
SOURCES = ('evaluate.py', 'evaluation_report.py', 'evaluation.html', 'source_benchmark.json', 'viewer_data.py',
           'review.py', 'experiments.py', 'requirements.txt', 'grouped_validation.py')
README = """# CryoTrust · Discovery in Focus · Offline evaluation

Open evaluation/dashboard.html directly. Keep this companion separate from the
blind viewer. The snapshot contains rankings, queues and their provenance.
The selector panel uses saved grouped results for the verified Dataset 3
baseline. Rebuilding this dashboard checks aggregate counts. To refit both
selector modes, use selector_validation.py in the separate source package.
Review all imported method names and features for sharing permission.

To reproduce the aggregates, obtain the matching reference key separately.
Use Python 3.10 or newer and a fresh output folder. From this directory run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python evaluation_report.py snapshot /path/to/key.csv reproduced --review-fraction {fraction}
```

Compare the dashboard and CSVs under reproduced/ with evaluation/. Keep the
reference key and regenerated private/ files local. See EVALUATION.md for
definitions and full-repository commands. source.json lists archive checksums.

Derived from Berger & Darrow, Dataset 3 v1, https://zenodo.org/records/24786597
under CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. The evaluation
measures reference selection on released images.
"""


def package(snapshot, evaluation, target):
    if target.exists():
        raise FileExistsError(target)
    manifest = snapshot/'manifest.json'
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    report = json.loads((evaluation/'report.json').read_text(encoding='utf-8'))
    if (sha(manifest) != report['prediction_manifest_sha256']
            or meta['experiment_id'] != report['experiment']):
        raise ValueError('Report and snapshot differ')
    checked_rankings(snapshot, meta)
    guide = (ROOT/'EVALUATION.md').read_text(encoding='utf-8')
    guide = guide.replace('](INTEGRATION.md)', f']({INTEGRATION_GUIDE})')
    files = {'README.md': README.format(fraction=report['review_fraction']).encode(),
             'EVALUATION.md': guide.encode('utf-8'),
             'snapshot/manifest.json': manifest.read_bytes()}

    def include(path, name, digest):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Changed file in evaluation package: {name}')
        files[name] = data

    for name in SOURCES:
        include(ROOT/name, name, report['sources'][name])
    for name, digest in meta['outputs'].items():
        include(snapshot/name, 'snapshot/'+name, digest)
    outputs = ['dashboard.html', 'metrics.csv', 'gaps.csv']
    if 'grouped' in meta:
        outputs.extend(['selection.csv', 'logo.csv', 'components.csv'])
    if len(meta['methods']) > 1:
        outputs.append('paired.csv')
    for name in outputs:
        include(evaluation/name, 'evaluation/'+name, report['outputs'][name])
    info = dict(revision=report['revision'], experiment=report['experiment'],
                sha256={k: hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files['source.json'] = json.dumps(info, indent=2, sort_keys=True).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp)/'evaluation.zip'
        with ZipFile(archive, 'x') as z:
            for name, content in files.items():
                z.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
        archive.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'evaluation', 'target'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    package(args.snapshot, args.evaluation, args.target)
    print(f'Created {args.target}')
